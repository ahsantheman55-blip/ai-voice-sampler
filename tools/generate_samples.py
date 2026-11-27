#!/usr/bin/env python3
"""Generate a short AI-voice sampler for Ahsan Ali.

All clips read the same professorial English text. Voices are synthesised with
Piper and Kokoro, scored for clarity (Whisper word-error rate) and naturalness
(UTMOS), then the broken or robotic ones are dropped. The Ice Age sample voice
(Piper en_GB-aru-medium speaker 03) is always kept and listed first.

This script is also the record of how to rebuild a chosen voice for a later
overnight audiobook: see voices.json for engine, model, speaker and licence.
"""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/workspace/ai-voice-sampler")
VOICES_DIR = Path("/workspace/tts/voices")
KOKORO_MODEL = Path("/workspace/tts/kokoro/kokoro-v1.0.onnx")
KOKORO_VOICES = Path("/workspace/tts/kokoro/voices-v1.0.bin")
VENV_PY = Path("/workspace/tts/venv/bin/python")
WAV_DIR = ROOT / "work" / "wavs"
SCORE_PATH = ROOT / "work" / "scores.json"
SITE = ROOT / "site"
AUDIO = SITE / "audio"
TEXT = (
    "Good evening. Tonight we travel back twenty thousand years, to the coldest "
    "days of the last Ice Age, when the ice sheets reached as far south as "
    "Yorkshire. That age is called the Pleistocene."
)
PIPER_LENGTH_SCALE = 1.05
KOKORO_SPEED = 0.98
MP3_BITRATE = "128k"
ICE_AGE = ("piper", "en_GB-aru-medium", "03")

# Voices we will not run, and why. Kept here so the same exclusions apply if we
# later expand the overnight audiobook pipeline.
EXCLUSIONS = [
    {
        "engine": "piper",
        "model": "en_GB-alan-low",
        "reason": "All Rights Reserved (Mycroft Alan Pope / apope voice). Licence is not open.",
    },
    {
        "engine": "piper",
        "model": "en_GB-alan-medium",
        "reason": "All Rights Reserved (Mycroft Alan Pope / apope voice). Licence is not open.",
    },
    {
        "engine": "piper",
        "model": "en_US-lessac-high",
        "reason": "Lessac / Voice Factory Blizzard 2013 research licence only; not a general open licence that allows this public sampler.",
    },
    {
        "engine": "piper",
        "model": "en_US-lessac-medium",
        "reason": "Lessac / Voice Factory Blizzard 2013 research licence only; not a general open licence that allows this public sampler.",
    },
    {
        "engine": "piper",
        "model": "en_US-lessac-low",
        "reason": "Lessac / Voice Factory Blizzard 2013 research licence only; not a general open licence that allows this public sampler.",
    },
    {
        "engine": "piper",
        "model": "en_US-amy-medium",
        "reason": "Licence unclear: model card says 'See URL' and points at the Mycroft mimic3-voices repo, which does not clearly licence a voice named Amy.",
    },
    {
        "engine": "piper",
        "model": "en_US-amy-low",
        "reason": "Licence unclear (same as amy-medium) and a lower-quality duplicate.",
    },
    {
        "engine": "piper",
        "model": "en_US-danny-low",
        "reason": "Licence unclear: model card says 'See URL' and points at the Mycroft mimic3-voices repo, which does not clearly licence a voice named Danny.",
    },
    {
        "engine": "piper",
        "model": "en_US-kusal-medium",
        "reason": "Licence unclear: model card says 'See URL' and points at Mycroft mimic2, with no clear licence for this named voice.",
    },
    {
        "engine": "piper",
        "model": "en_US-arctic-medium",
        "reason": "Eleven of the eighteen speakers are distributed without a licence statement. The seven CMU-licensed speakers were not used, to avoid mixing licensed and unlicensed speakers from the same model.",
    },
    {
        "engine": "piper",
        "model": "en_US-l2arctic-medium",
        "reason": "Not used: L2-English speakers, and not needed once native English professor voices were available. Licence would have been CC BY-NC 4.0.",
    },
    {
        "engine": "piper",
        "model": "en_US-reza_ibrahim-medium",
        "reason": "Not used: a Persian/English Quran-reading voice, not a professor-style lecture voice, even though the dataset is CC0.",
    },
    {
        "engine": "piper",
        "model": "en_US-libritts-high",
        "reason": "Skipped as a near-duplicate of libritts_r (same 904 LibriTTS speakers); the requested libritts_r model was used instead.",
    },
]

# Licence + known metadata for models we do run. quality is the Piper quality
# we actually load (high preferred over medium over low).
PIPER_MODELS = {
    "en_GB-alba-medium": {
        "licence": "CC BY 4.0",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "dataset": "CSTR Alba (University of Edinburgh)",
        "gender": "female",
        "accent": "Scottish",
        "region": "Scotland",
        "display": "Alba",
    },
    "en_GB-aru-medium": {
        "licence": "CC BY 4.0",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "dataset": "ARU speech corpus, University of Liverpool (finetuned from Hi-Fi TTS reader 92, also CC BY 4.0)",
        "gender": None,  # per speaker, from F0
        "accent": "British",
        "region": "Great Britain",
        "display": "ARU",
        "multi": True,
    },
    "en_GB-cori-high": {
        "licence": "Public domain",
        "licence_url": "https://librivox.org",
        "dataset": "LibriVox recordings of Cori Samuel, trained by Bryce Beattie",
        "gender": "female",
        "accent": "British",
        "region": "Great Britain",
        "display": "Cori",
    },
    "en_GB-jenny_dioco-medium": {
        "licence": "Jenny TTS Dataset licence (attribution required; commercial use permitted)",
        "licence_url": "https://github.com/dioco-group/jenny-tts-dataset",
        "dataset": "Jenny TTS Dataset (Jenny (Dioco))",
        "gender": "female",
        "accent": "Irish",
        "region": "Ireland",
        "display": "Jenny (Dioco)",
        "attribution": "Jenny (Dioco)",
    },
    "en_GB-northern_english_male-medium": {
        "licence": "CC BY-SA 4.0",
        "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "dataset": "OpenSLR 83, northern English male",
        "gender": "male",
        "accent": "British",
        "region": "Northern England",
        "display": "Northern English male",
    },
    "en_GB-semaine-medium": {
        "licence": "CC BY-NC-SA 4.0",
        "licence_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "dataset": "DFKI SEMAINE (MaryTTS)",
        "gender": None,
        "accent": "British",
        "region": "Great Britain",
        "display": "SEMAINE",
        "multi": True,
        "speaker_meta": {
            "prudence": {"gender": "female", "display": "Prudence"},
            "spike": {"gender": "male", "display": "Spike"},
            "obadiah": {"gender": "male", "display": "Obadiah"},
            "poppy": {"gender": "female", "display": "Poppy"},
        },
    },
    "en_GB-southern_english_female-low": {
        "licence": "CC BY-SA 4.0",
        "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "dataset": "OpenSLR 83, southern English female",
        "gender": "female",
        "accent": "British",
        "region": "Southern England",
        "display": "Southern English female",
    },
    "en_GB-vctk-medium": {
        "licence": "CC BY 4.0",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "dataset": "CSTR VCTK Corpus, University of Edinburgh",
        "gender": None,
        "accent": "British",
        "region": "Various",
        "display": "VCTK",
        "multi": True,
    },
    "en_US-bryce-medium": {
        "licence": "Public domain",
        "licence_url": "https://brycebeattie.com/files/tts/",
        "dataset": "Public-domain recordings, trained by Bryce Beattie",
        "gender": "male",
        "accent": "American",
        "region": "United States",
        "display": "Bryce",
    },
    "en_US-hfc_female-medium": {
        "licence": "CC BY-NC-SA 4.0",
        "licence_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "dataset": "Hi-Fi-CAPTAIN (NICT)",
        "gender": "female",
        "accent": "American",
        "region": "United States",
        "display": "Hi-Fi-CAPTAIN female",
    },
    "en_US-hfc_male-medium": {
        "licence": "CC BY-NC-SA 4.0",
        "licence_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "dataset": "Hi-Fi-CAPTAIN (NICT)",
        "gender": "male",
        "accent": "American",
        "region": "United States",
        "display": "Hi-Fi-CAPTAIN male",
    },
    "en_US-hifi_tts_92-medium": {
        "licence": "CC BY 4.0",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "dataset": "NVIDIA Hi-Fi TTS, LibriVox reader 92 (Cori Samuel)",
        "gender": "female",
        "accent": "American",
        "region": "United States",
        "display": "Hi-Fi TTS 92",
    },
    "en_US-joe-medium": {
        "licence": "CC0",
        "licence_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "dataset": "OHF Voice datasets (Joe)",
        "gender": "male",
        "accent": "American",
        "region": "United States",
        "display": "Joe",
    },
    "en_US-john-medium": {
        "licence": "Public domain",
        "licence_url": "https://librivox.org",
        "dataset": "LibriVox recordings, trained by Bryce Beattie",
        "gender": "male",
        "accent": "American",
        "region": "United States",
        "display": "John",
    },
    "en_US-kathleen-medium": {
        "licence": "CC0",
        "licence_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "dataset": "OHF Voice datasets (Kathleen)",
        "gender": "female",
        "accent": "American",
        "region": "United States",
        "display": "Kathleen",
    },
    "en_US-kristin-medium": {
        "licence": "Public domain",
        "licence_url": "https://librivox.org",
        "dataset": "LibriVox recordings, trained by Bryce Beattie",
        "gender": "female",
        "accent": "American",
        "region": "United States",
        "display": "Kristin",
    },
    "en_US-libritts_r-medium": {
        "licence": "CC BY 4.0",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "dataset": "LibriTTS-R (OpenSLR 141), train-clean-360",
        "gender": None,
        "accent": "American",
        "region": "United States",
        "display": "LibriTTS-R",
        "multi": True,
    },
    "en_US-ljspeech-high": {
        "licence": "Public domain",
        "licence_url": "https://keithito.com/LJ-Speech-Dataset/",
        "dataset": "LJ Speech Dataset",
        "gender": "female",
        "accent": "American",
        "region": "United States",
        "display": "LJ Speech",
    },
    "en_US-mike-medium": {
        "licence": "CC0",
        "licence_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "dataset": "OHF Voice datasets (Mike)",
        "gender": "male",
        "accent": "American",
        "region": "United States",
        "display": "Mike",
    },
    "en_US-norman-medium": {
        "licence": "Public domain",
        "licence_url": "https://librivox.org",
        "dataset": "LibriVox recordings, trained by Bryce Beattie",
        "gender": "male",
        "accent": "American",
        "region": "United States",
        "display": "Norman",
    },
    "en_US-ryan-high": {
        "licence": "CC BY-NC-SA 4.0",
        "licence_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "dataset": "RyanSpeech",
        "gender": "male",
        "accent": "American",
        "region": "United States",
        "display": "Ryan",
    },
    "en_US-sam-medium": {
        "licence": "Apache-2.0",
        "licence_url": "https://www.apache.org/licenses/LICENSE-2.0",
        "dataset": "Sam Accenture non-binary voice files",
        "gender": "non-binary",
        "accent": "American",
        "region": "United States",
        "display": "Sam",
    },
}

KOKORO_META = {
    # British
    "bf_alice": {"gender": "female", "accent": "British", "display": "Alice"},
    "bf_emma": {"gender": "female", "accent": "British", "display": "Emma"},
    "bf_isabella": {"gender": "female", "accent": "British", "display": "Isabella"},
    "bf_lily": {"gender": "female", "accent": "British", "display": "Lily"},
    "bm_daniel": {"gender": "male", "accent": "British", "display": "Daniel"},
    "bm_fable": {"gender": "male", "accent": "British", "display": "Fable"},
    "bm_george": {"gender": "male", "accent": "British", "display": "George"},
    "bm_lewis": {"gender": "male", "accent": "British", "display": "Lewis"},
    # American
    "af_alloy": {"gender": "female", "accent": "American", "display": "Alloy"},
    "af_aoede": {"gender": "female", "accent": "American", "display": "Aoede"},
    "af_bella": {"gender": "female", "accent": "American", "display": "Bella"},
    "af_heart": {"gender": "female", "accent": "American", "display": "Heart"},
    "af_jessica": {"gender": "female", "accent": "American", "display": "Jessica"},
    "af_kore": {"gender": "female", "accent": "American", "display": "Kore"},
    "af_nicole": {"gender": "female", "accent": "American", "display": "Nicole"},
    "af_nova": {"gender": "female", "accent": "American", "display": "Nova"},
    "af_river": {"gender": "female", "accent": "American", "display": "River"},
    "af_sarah": {"gender": "female", "accent": "American", "display": "Sarah"},
    "af_sky": {"gender": "female", "accent": "American", "display": "Sky"},
    "am_adam": {"gender": "male", "accent": "American", "display": "Adam"},
    "am_echo": {"gender": "male", "accent": "American", "display": "Echo"},
    "am_eric": {"gender": "male", "accent": "American", "display": "Eric"},
    "am_fenrir": {"gender": "male", "accent": "American", "display": "Fenrir"},
    "am_liam": {"gender": "male", "accent": "American", "display": "Liam"},
    "am_michael": {"gender": "male", "accent": "American", "display": "Michael"},
    "am_onyx": {"gender": "male", "accent": "American", "display": "Onyx"},
    "am_puck": {"gender": "male", "accent": "American", "display": "Puck"},
    "am_santa": {"gender": "male", "accent": "American", "display": "Santa"},
}
KOKORO_LICENCE = {
    "licence": "Apache-2.0",
    "licence_url": "https://www.apache.org/licenses/LICENSE-2.0",
    "dataset": "Kokoro 82M official voices (hexgrad/Kokoro-82M)",
}

# How we group accents on the page.
BRITISH_ACCENTS = {"British", "Scottish", "Welsh", "Northern Irish"}
AMERICAN_ACCENTS = {"American"}


def slug(engine, model, speaker):
    sp = speaker if speaker not in (None, "", "-") else "default"
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{engine}_{model}_{sp}")
    return safe


def parse_vctk():
    path = ROOT / "data" / "vctk-speaker-info.txt"
    info = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        sid, _age, gender, accent = parts[0], parts[1], parts[2], parts[3]
        region = " ".join(parts[4:]) if len(parts) > 4 else ""
        # Drop trailing comments in parentheses from region for the short label
        region = re.sub(r"\(.*$", "", region).strip()
        g = {"F": "female", "M": "male"}.get(gender, None)
        # Normalise accent labels
        acc_map = {
            "English": "British",
            "Scottish": "Scottish",
            "Welsh": "Welsh",
            "NorthernIrish": "Northern Irish",
            "Irish": "Irish",
            "American": "American",
            "Canadian": "Canadian",
            "Australian": "Australian",
            "SouthAfrican": "South African",
            "Indian": "Indian",
            "NewZealand": "New Zealand",
            "Unknown": "Other",
            "British": "British",
        }
        acc = acc_map.get(accent, accent)
        info[sid] = {"gender": g, "accent": acc, "region": region or acc}
    return info


def load_piper_config(model):
    p = VOICES_DIR / f"{model}.onnx.json"
    return json.loads(p.read_text())


def list_piper_candidates(vctk_info, libritts_limit=48):
    cands = []
    for model, meta in PIPER_MODELS.items():
        onnx = VOICES_DIR / f"{model}.onnx"
        if not onnx.exists():
            print(f"missing model {model}, skipping", flush=True)
            continue
        cfg = load_piper_config(model)
        smap = cfg.get("speaker_id_map") or {}
        if meta.get("multi"):
            if model == "en_GB-aru-medium":
                # All 12 speakers, in numeric label order
                items = sorted(smap.items(), key=lambda kv: int(kv[0]))
                for name, sid in items:
                    cands.append({
                        "engine": "piper",
                        "model": model,
                        "speaker": name,
                        "speaker_id": int(sid),
                        "gender": None,
                        "accent": "British",
                        "region": "Great Britain",
                        "display": f"ARU speaker {name}",
                        "priority": "named-multi",
                    })
            elif model == "en_GB-semaine-medium":
                for name, sid in smap.items():
                    sm = meta["speaker_meta"][name]
                    cands.append({
                        "engine": "piper",
                        "model": model,
                        "speaker": name,
                        "speaker_id": int(sid),
                        "gender": sm["gender"],
                        "accent": "British",
                        "region": "Great Britain",
                        "display": f"SEMAINE {sm['display']}",
                        "priority": "named-multi",
                    })
            elif model == "en_GB-vctk-medium":
                for name, sid in sorted(smap.items()):
                    vi = vctk_info.get(name, {})
                    cands.append({
                        "engine": "piper",
                        "model": model,
                        "speaker": name,
                        "speaker_id": int(sid),
                        "gender": vi.get("gender"),
                        "accent": vi.get("accent") or "British",
                        "region": vi.get("region") or "",
                        "display": f"VCTK {name}",
                        "priority": "vctk",
                    })
            elif model == "en_US-libritts_r-medium":
                # Evenly spaced subset of the 904 speakers, by numeric id
                keys = sorted(smap.keys(), key=lambda k: int(k))
                n = len(keys)
                step = max(1, n // libritts_limit)
                chosen = keys[::step][:libritts_limit]
                for name in chosen:
                    cands.append({
                        "engine": "piper",
                        "model": model,
                        "speaker": name,
                        "speaker_id": int(smap[name]),
                        "gender": None,
                        "accent": "American",
                        "region": "United States",
                        "display": f"LibriTTS-R speaker {name}",
                        "priority": "libritts",
                    })
        else:
            cands.append({
                "engine": "piper",
                "model": model,
                "speaker": None,
                "speaker_id": None,
                "gender": meta["gender"],
                "accent": meta["accent"],
                "region": meta.get("region") or "",
                "display": meta["display"],
                "priority": "named",
            })
    return cands


def list_kokoro_candidates():
    cands = []
    for voice, meta in KOKORO_META.items():
        cands.append({
            "engine": "kokoro",
            "model": "kokoro-v1.0",
            "speaker": voice,
            "speaker_id": None,
            "gender": meta["gender"],
            "accent": meta["accent"],
            "region": "Great Britain" if meta["accent"] == "British" else "United States",
            "display": meta["display"],
            "priority": "kokoro",
        })
    return cands


def write_wav(path, audio, sr):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    # trim silence
    idx = np.where(np.abs(audio) > 0.01)[0]
    if len(idx):
        start = max(0, idx[0] - int(0.05 * sr))
        end = min(len(audio), idx[-1] + int(0.15 * sr))
        audio = audio[start:end]
    # peak-normalise to about -3 dBFS so clips are equally loud
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0:
        audio = audio * (0.70 / peak)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    return float(len(audio) / sr), peak


def synth_piper(cands):
    from piper import PiperVoice, SynthesisConfig

    by_model = defaultdict(list)
    for c in cands:
        if c["engine"] == "piper":
            by_model[c["model"]].append(c)
    for model, items in by_model.items():
        onnx = VOICES_DIR / f"{model}.onnx"
        print(f"piper load {model} ({len(items)} speakers)", flush=True)
        voice = PiperVoice.load(str(onnx))
        sr = voice.config.sample_rate
        for c in items:
            out = WAV_DIR / f"{slug('piper', model, c['speaker'] or 'default')}.wav"
            if out.exists() and out.stat().st_size > 1000:
                print(f"  skip existing {out.name}", flush=True)
                continue
            sid = c["speaker_id"]
            cfg_kw = {"length_scale": PIPER_LENGTH_SCALE}
            if sid is not None:
                cfg_kw["speaker_id"] = int(sid)
            cfg = SynthesisConfig(**cfg_kw)
            try:
                parts = [ch.audio_float_array for ch in voice.synthesize(TEXT, cfg)]
                audio = np.concatenate(parts) if parts else np.zeros(1, np.float32)
                dur, _ = write_wav(out, audio, sr)
                print(f"  ok {out.name} {dur:.1f}s", flush=True)
            except Exception as e:
                print(f"  FAIL {model} {c['speaker']}: {e}", flush=True)
        del voice


def synth_kokoro(cands):
    from kokoro_onnx import Kokoro

    items = [c for c in cands if c["engine"] == "kokoro"]
    if not items:
        return
    print(f"kokoro load ({len(items)} voices)", flush=True)
    koko = Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))
    available = set(koko.get_voices())
    for c in items:
        if c["speaker"] not in available:
            print(f"  missing kokoro voice {c['speaker']}", flush=True)
            continue
        out = WAV_DIR / f"{slug('kokoro', 'kokoro-v1.0', c['speaker'])}.wav"
        if out.exists() and out.stat().st_size > 1000:
            print(f"  skip existing {out.name}", flush=True)
            continue
        lang = "en-gb" if c["accent"] == "British" else "en-us"
        try:
            audio, sr = koko.create(TEXT, voice=c["speaker"], speed=KOKORO_SPEED, lang=lang)
            dur, _ = write_wav(out, audio, sr)
            print(f"  ok {out.name} {dur:.1f}s", flush=True)
        except Exception as e:
            print(f"  FAIL kokoro {c['speaker']}: {e}", flush=True)


def wav_info(path):
    import parselmouth

    snd = parselmouth.Sound(str(path))
    dur = float(snd.duration)
    f0 = snd.to_pitch().selected_array["frequency"]
    f0 = f0[f0 > 0]
    med = float(np.median(f0)) if len(f0) else 0.0
    sd = float(np.std(f0)) if len(f0) else 0.0
    # peak and RMS from the raw file
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(data))) if len(data) else 0.0
    rms = float(np.sqrt(np.mean(data * data))) if len(data) else 0.0
    return {"duration": dur, "f0_median": med, "f0_sd": sd, "peak": peak, "rms": rms, "sr": sr}


def word_error_rate(ref, hyp):
    def norm(s):
        return re.sub(r"[^a-z ]", " ", s.lower()).split()

    r, h = norm(ref), norm(hyp)
    if not r:
        return 1.0
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = np.arange(len(r) + 1)
    d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(
                d[i - 1, j] + 1,
                d[i, j - 1] + 1,
                d[i - 1, j - 1] + (r[i - 1] != h[j - 1]),
            )
    return d[-1, -1] / len(r)


def score_all(cands):
    from faster_whisper import WhisperModel
    import librosa
    import torch

    print("loading Whisper base.en and UTMOS", flush=True)
    asr = WhisperModel("base.en", device="cpu", compute_type="int8")
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    utmos.eval()

    results = []
    for i, c in enumerate(cands, 1):
        path = WAV_DIR / f"{slug(c['engine'], c['model'], c['speaker'] or 'default')}.wav"
        rec = dict(c)
        rec["wav"] = str(path)
        if not path.exists():
            rec["error"] = "no wav"
            rec["keep_candidate"] = False
            results.append(rec)
            print(f"[{i}/{len(cands)}] MISSING {path.name}", flush=True)
            continue
        try:
            info = wav_info(path)
            rec.update(info)
            y, _sr = librosa.load(str(path), sr=16000)
            # UTMOS on the whole (short) clip
            with torch.no_grad():
                rec["utmos"] = float(utmos(torch.from_numpy(y).unsqueeze(0), 16000))
            segs, _ = asr.transcribe(y, language="en")
            segs = list(segs)
            rec["transcript"] = " ".join(s.text for s in segs).strip()
            rec["wer"] = word_error_rate(TEXT, rec["transcript"])
            rec["pleistocene_ok"] = "pleistocene" in re.sub(r"[^a-z ]", " ", rec["transcript"].lower())
            words = len(re.sub(r"[^a-z ]", " ", TEXT.lower()).split())
            rec["wpm"] = (words / rec["duration"] * 60) if rec["duration"] else 0
        except Exception as e:
            rec["error"] = str(e)
            rec["keep_candidate"] = False
            print(f"[{i}/{len(cands)}] FAIL {path.name}: {e}", flush=True)
            results.append(rec)
            continue
        print(
            f"[{i}/{len(cands)}] {path.name} {rec['duration']:.1f}s F0 {rec['f0_median']:.0f} "
            f"UTMOS {rec['utmos']:.2f} WER {rec['wer']:.3f} pl={rec['pleistocene_ok']}",
            flush=True,
        )
        results.append(rec)
    SCORE_PATH.write_text(json.dumps(results, indent=2))
    return results


def infer_gender(rec):
    if rec.get("gender") in ("male", "female", "non-binary"):
        return rec["gender"]
    f0 = rec.get("f0_median") or 0
    # Typical speaking F0 split, with a small buffer
    if f0 <= 0:
        return "unknown"
    if f0 < 165:
        return "male"
    return "female"


def quality_ok(rec):
    if rec.get("error") or not rec.get("duration"):
        return False, rec.get("error") or "no duration"
    if rec["duration"] < 6:
        return False, f"too short ({rec['duration']:.1f}s)"
    if rec["duration"] > 22:
        return False, f"too long ({rec['duration']:.1f}s)"
    if rec.get("peak", 0) < 0.05 or rec.get("rms", 0) < 0.01:
        return False, "almost silent"
    if rec.get("wer", 1) > 0.28:
        return False, f"unclear speech (WER {rec['wer']:.3f})"
    if rec.get("utmos", 0) < 2.90:
        return False, f"robotic or low naturalness (UTMOS {rec['utmos']:.2f})"
    if rec.get("f0_median", 0) <= 0:
        return False, "no detectable pitch"
    return True, "ok"


def is_ice_age(rec):
    return (
        rec.get("engine") == ICE_AGE[0]
        and rec.get("model") == ICE_AGE[1]
        and str(rec.get("speaker")) == ICE_AGE[2]
    )


def family(rec):
    """named / aru / semaine / vctk / libritts / kokoro, for selection quotas."""
    if rec["engine"] == "kokoro":
        return "kokoro"
    m = rec["model"]
    if "aru" in m:
        return "aru"
    if "semaine" in m:
        return "semaine"
    if "vctk" in m:
        return "vctk"
    if "libritts" in m:
        return "libritts"
    return "named"


def pick(results, target_min=30, target_max=60):
    passed, failed = [], []
    ice = None
    for rec in results:
        rec = dict(rec)
        rec["gender"] = infer_gender(rec)
        ok, why = quality_ok(rec)
        rec["quality_ok"] = ok
        rec["quality_note"] = why
        if is_ice_age(rec):
            ice = rec
            # Always keep the Ice Age voice even if a metric wobbles
            rec["quality_ok"] = True
            rec["forced"] = "ice-age-sample"
            continue
        if ok:
            passed.append(rec)
        else:
            failed.append(rec)

    # Start with every passing named Piper voice, all passing ARU and SEMAINE,
    # and all passing Kokoro British voices. Then fill with the best of the
    # larger sets, with some gender and accent diversity.
    selected = []
    if ice:
        selected.append(ice)

    def sort_key(r):
        return (-(r.get("utmos") or 0), r.get("wer") or 1)

    buckets = defaultdict(list)
    for r in passed:
        buckets[family(r)].append(r)
    for k in buckets:
        buckets[k].sort(key=sort_key)

    def take(rows, n=None):
        out = []
        for r in rows:
            if n is not None and len(out) >= n:
                break
            # de-dup by engine/model/speaker
            key = (r["engine"], r["model"], r.get("speaker"))
            if any((s["engine"], s["model"], s.get("speaker")) == key for s in selected + out):
                continue
            out.append(r)
        return out

    selected += take(buckets["named"])
    selected += take(buckets["aru"])
    selected += take(buckets["semaine"])
    # Kokoro British first (all that passed), then best American Kokoro
    kok_br = [r for r in buckets["kokoro"] if r.get("accent") == "British"]
    kok_am = [r for r in buckets["kokoro"] if r.get("accent") != "British"]
    selected += take(kok_br)
    selected += take(kok_am, 8)

    def diverse_take(rows, n, already):
        """Pick up to n, preferring gender and accent diversity and professor-like F0."""
        picked = []

        def prof_bonus(r):
            f0 = r.get("f0_median") or 0
            g = r.get("gender")
            bonus = 0
            if g == "male" and 90 <= f0 <= 155:
                bonus += 0.15
            if g == "female" and 160 <= f0 <= 230:
                bonus += 0.15
            # Prefer British Isles for VCTK when filling a lecture sampler
            if r.get("accent") in BRITISH_ACCENTS | {"Irish"}:
                bonus += 0.05
            return (r.get("utmos") or 0) + bonus

        remaining = [r for r in rows if (r["engine"], r["model"], r.get("speaker"))
                     not in {(s["engine"], s["model"], s.get("speaker")) for s in already}]
        remaining.sort(key=prof_bonus, reverse=True)
        used_acc_g = defaultdict(int)
        for r in remaining:
            if len(picked) >= n:
                break
            key = (r.get("gender"), r.get("accent"))
            # Don't let one accent+gender crowd out the rest
            if used_acc_g[key] >= max(2, n // 4) and any(used_acc_g[k] == 0 for k in
                                                          [(g, a) for g in ("male", "female")
                                                           for a in {x.get("accent") for x in remaining}]):
                # allow a couple per cell, then skip if others are empty; simple cap:
                pass
            if used_acc_g[key] >= 3:
                continue
            picked.append(r)
            used_acc_g[key] += 1
        # If we still have slots, fill ignoring the cap
        if len(picked) < n:
            have = {(p["engine"], p["model"], p.get("speaker")) for p in picked}
            for r in remaining:
                if len(picked) >= n:
                    break
                key = (r["engine"], r["model"], r.get("speaker"))
                if key not in have:
                    picked.append(r)
                    have.add(key)
        return picked

    selected += diverse_take(buckets["vctk"], 10, selected)
    selected += diverse_take(buckets["libritts"], 8, selected)

    # If we are under the minimum, add the next-best remaining passing voices
    if len(selected) < target_min:
        rest = sorted(passed, key=sort_key)
        selected += take(rest, target_min - len(selected))

    # If we are over the maximum, trim from the largest multi-speaker sets first,
    # never dropping the Ice Age voice or named single-speaker Piper voices.
    def droppable(r):
        if is_ice_age(r):
            return False
        return family(r) in ("vctk", "libritts") or (
            family(r) == "kokoro" and r.get("accent") == "American"
        )

    if len(selected) > target_max:
        keep, drop_pool = [], []
        for r in selected:
            (drop_pool if droppable(r) else keep).append(r)
        drop_pool.sort(key=sort_key)  # worst first
        need_drop = len(keep) + len(drop_pool) - target_max
        selected = keep + drop_pool[need_drop:]

    # Anything that passed but was not selected, for the report
    sel_keys = {(s["engine"], s["model"], s.get("speaker")) for s in selected}
    not_selected = []
    for r in passed:
        key = (r["engine"], r["model"], r.get("speaker"))
        if key not in sel_keys and not is_ice_age(r):
            rr = dict(r)
            rr["quality_note"] = "passed checks but not selected, to keep the page to a high-quality shortlist"
            not_selected.append(rr)
    return selected, failed + not_selected


def describe(rec):
    g = rec.get("gender") or "voice"
    acc = rec.get("accent") or ""
    f0 = rec.get("f0_median") or 0
    sd = rec.get("f0_sd") or 0
    if g == "male":
        pitch = "deep" if f0 < 120 else ("mid-range" if f0 < 145 else "lighter")
    elif g == "female":
        pitch = "lower" if f0 < 180 else ("mid-range" if f0 < 210 else "bright")
    else:
        pitch = "mid-range"
    mood = "calm" if sd < 28 else ("steady" if sd < 45 else "lively")
    who = f"{acc} {g}" if acc else g
    return f"{who}, {pitch} and {mood}"


def engine_bit(rec):
    if rec["engine"] == "piper":
        sp = rec.get("speaker")
        if sp:
            if rec["model"].startswith("en_GB-aru"):
                return f"Piper aru speaker {sp}"
            if rec["model"].startswith("en_GB-vctk"):
                return f"Piper VCTK {sp}"
            if rec["model"].startswith("en_GB-semaine"):
                return f"Piper SEMAINE {sp}"
            if "libritts" in rec["model"]:
                return f"Piper LibriTTS-R speaker {sp}"
            return f"Piper {rec['model']} speaker {sp}"
        disp = PIPER_MODELS.get(rec["model"], {}).get("display")
        if disp:
            return f"Piper {disp}"
        short = rec["model"].split("-", 1)[1]
        short = re.sub(r"-(low|medium|high)$", "", short).replace("_", " ")
        return f"Piper {short}"
    if rec["engine"] == "kokoro":
        return f"Kokoro {rec['speaker']}"
    return rec["engine"]


def section_group(rec):
    acc = rec.get("accent") or "Other"
    if acc in BRITISH_ACCENTS:
        return "British"
    if acc in AMERICAN_ACCENTS:
        return "American"
    return "Other"


def assign_order(selected):
    """Voice 1 is the Ice Age voice. The rest follow the page sections."""
    ice = [r for r in selected if is_ice_age(r)]
    rest = [r for r in selected if not is_ice_age(r)]

    def sk(r):
        g = {"female": 0, "male": 1, "non-binary": 2, "unknown": 3}.get(r.get("gender"), 4)
        sg = {"British": 0, "American": 1, "Other": 2}.get(section_group(r), 3)
        # named and kokoro before multi-speaker in the same group
        fam = {"named": 0, "kokoro": 1, "aru": 2, "semaine": 3, "vctk": 4, "libritts": 5}.get(family(r), 6)
        return (g, sg, fam, -(r.get("utmos") or 0))

    rest.sort(key=sk)
    ordered = ice + rest
    for i, r in enumerate(ordered, 1):
        r["number"] = i
        r["gender"] = infer_gender(r)
        r["short_description"] = describe(r)
        r["engine_label"] = engine_bit(r)
        r["label"] = f"Voice {i}: {r['short_description']} ({r['engine_label']})"
        r["ice_age_sample"] = is_ice_age(r)
        r["section"] = section_group(r)
        r["audio"] = f"audio/voice-{i:02d}.mp3"
    return ordered


def encode_mp3(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
        "-codec:a", "libmp3lame", "-b:a", MP3_BITRATE,
        "-ac", "1", str(dest),
    ]
    subprocess.check_call(cmd)


def licence_of(rec):
    if rec["engine"] == "kokoro":
        return KOKORO_LICENCE
    return PIPER_MODELS[rec["model"]]


def to_voices_json(ordered, excluded_run):
    voices = []
    for r in ordered:
        lic = licence_of(r)
        voices.append({
            "number": r["number"],
            "engine": r["engine"],
            "model": r["model"],
            "speaker": r.get("speaker"),
            "speaker_id": r.get("speaker_id"),
            "gender": r.get("gender"),
            "accent": r.get("accent"),
            "region": r.get("region") or "",
            "licence": lic["licence"],
            "licence_url": lic.get("licence_url") or "",
            "dataset": lic.get("dataset") or "",
            "display": r.get("display"),
            "description": r["short_description"],
            "label": r["label"],
            "audio": r["audio"],
            "ice_age_sample": bool(r.get("ice_age_sample")),
            "length_scale": PIPER_LENGTH_SCALE if r["engine"] == "piper" else None,
            "speed": KOKORO_SPEED if r["engine"] == "kokoro" else None,
            "quality": {
                "wer": round(r.get("wer", 0), 3),
                "utmos": round(r.get("utmos", 0), 2),
                "f0_median": round(r.get("f0_median", 0), 1),
                "f0_sd": round(r.get("f0_sd", 0), 1),
                "duration": round(r.get("duration", 0), 2),
                "wpm": round(r.get("wpm", 0), 1),
                "pleistocene_ok": bool(r.get("pleistocene_ok")),
            },
        })
    doc = {
        "title": "AI voice sampler",
        "text": TEXT,
        "generated": "2026-11-27",
        "mp3_bitrate_kbps": 128,
        "voices": voices,
        "excluded": EXCLUSIONS + excluded_run,
    }
    return doc


def build_page(ordered):
    def esc(s):
        return html.escape("" if s is None else str(s))

    ice = next(r for r in ordered if r.get("ice_age_sample"))
    female = [r for r in ordered if r.get("gender") == "female" and not r.get("ice_age_sample")]
    male = [r for r in ordered if r.get("gender") == "male" and not r.get("ice_age_sample")]
    other = [r for r in ordered if r.get("gender") not in ("female", "male")]

    def subgroups(rows):
        groups = [("British", []), ("American", []), ("Other", [])]
        gmap = {n: lst for n, lst in groups}
        for r in rows:
            gmap.get(r["section"], gmap["Other"]).append(r)
        return [(n, lst) for n, lst in groups if lst]

    def voice_block(r, extra_note=None, heading="h4"):
        notes = []
        if r.get("ice_age_sample"):
            notes.append("This is the voice from your Ice Age sample.")
        if extra_note:
            notes.append(extra_note)
        if r["engine"] == "piper" and r["model"] == "en_GB-jenny_dioco-medium":
            notes.append("Please attribute this voice as Jenny (Dioco) if you use it.")
        if "BY-NC" in licence_of(r)["licence"]:
            notes.append("This voice is licensed for non-commercial use.")
        cls = "voice ice" if r.get("ice_age_sample") else "voice"
        aria = f"Play voice {r['number']}, {r['short_description']}"
        note_p = "".join(f"<p>{esc(n)}</p>" for n in notes)
        return (
            f'<article class="{cls}" id="voice-{r["number"]}">\n'
            f'  <{heading}>Voice {r["number"]}: {esc(r["short_description"])} ({esc(r["engine_label"])})</{heading}>\n'
            f'  {note_p}\n'
            f'  <audio controls preload="none" src="{esc(r["audio"])}" aria-label="{esc(aria)}">'
            f"Your browser cannot play this audio here. Use the download link below.</audio>\n"
            f'  <p><a href="{esc(r["audio"])}" download>Download voice {r["number"]} as an MP3</a></p>\n'
            f"</article>\n"
        )

    def section_block(title, hid, rows):
        if not rows:
            return ""
        parts = [f'<h2 id="{hid}">{esc(title)}</h2>\n']
        for sg_name, sg_rows in subgroups(rows):
            sid = f"{hid}-{sg_name.lower()}"
            parts.append(f'<h3 id="{sid}">{esc(sg_name)} voices</h3>\n')
            for r in sg_rows:
                parts.append(voice_block(r))
        return "".join(parts)

    n_f = sum(1 for r in ordered if r.get("gender") == "female")
    n_m = sum(1 for r in ordered if r.get("gender") == "male")
    n_o = len(ordered) - n_f - n_m
    n_br = sum(1 for r in ordered if r["section"] == "British")
    n_am = sum(1 for r in ordered if r["section"] == "American")
    n_ot = sum(1 for r in ordered if r["section"] == "Other")

    # credits: unique models
    credit_lines = []
    seen = set()
    for r in ordered:
        lic = licence_of(r)
        key = (r["engine"], r["model"], lic["licence"])
        if key in seen:
            continue
        seen.add(key)
        if r["engine"] == "piper":
            credit_lines.append(
                f"<li>Piper model {esc(r['model'])}: {esc(lic['dataset'])}. "
                f"Licence: {esc(lic['licence'])}."
                + (f' See <a href="{esc(lic["licence_url"])}">{esc(lic["licence_url"])}</a>.'
                   if lic.get("licence_url") else "")
                + "</li>"
            )
        else:
            credit_lines.append(
                f"<li>Kokoro 82M official voices, including {esc(r['speaker'])}. "
                f"{esc(lic['dataset'])}. Licence: Apache-2.0. "
                f'<a href="https://www.apache.org/licenses/LICENSE-2.0">https://www.apache.org/licenses/LICENSE-2.0</a>.</li>'
            )
    # Don't list every kokoro voice separately
    credit_lines = [c for c in credit_lines if "Kokoro 82M" not in c]
    if any(r["engine"] == "kokoro" for r in ordered):
        kvoices = ", ".join(r["speaker"] for r in ordered if r["engine"] == "kokoro")
        credit_lines.append(
            "<li>Kokoro 82M official voices"
            f" ({esc(kvoices)}), from hexgrad/Kokoro-82M, running in kokoro-onnx. "
            "Licence: Apache-2.0. "
            '<a href="https://www.apache.org/licenses/LICENSE-2.0">https://www.apache.org/licenses/LICENSE-2.0</a>.</li>'
        )

    other_sec = ""
    if other:
        other_sec = '<h2 id="other">Other voices</h2>\n' + "".join(voice_block(r, heading="h3") for r in other)

    page = f"""<!DOCTYPE html>
<html lang="en-GB">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI voice samples</title>
<meta name="description" content="Short samples of openly licensed male and female professor voices, so you can pick favourites for later audiobooks.">
<style>
  body {{
    margin: 0 auto;
    max-width: 42rem;
    padding: 1rem 1.1rem 3rem;
    background: #f6f0e4;
    color: #1c1612;
    font-family: -apple-system, system-ui, "Segoe UI", sans-serif;
    font-size: 1.1rem;
    line-height: 1.55;
  }}
  h1, h2, h3, h4 {{ color: #3b2218; line-height: 1.3; }}
  h1 {{ font-size: 1.7rem; margin: 0 0 0.7rem; }}
  h2 {{ font-size: 1.35rem; margin: 1.8rem 0 0.6rem; padding-top: 0.55rem; border-top: 1px solid #c4b59a; }}
  h3 {{ font-size: 1.15rem; margin: 1.1rem 0 0.4rem; }}
  h4 {{ font-size: 1.05rem; margin: 0 0 0.3rem; }}
  p, ul {{ margin: 0 0 0.75rem; }}
  ul {{ padding-left: 1.2rem; }}
  a {{ color: #6b2a1f; }}
  a:visited {{ color: #4a3048; }}
  a:focus, audio:focus, button:focus {{ outline: 3px solid #1c1612; outline-offset: 3px; }}
  .skip {{ position: absolute; left: -999px; }}
  .skip:focus {{ position: static; left: auto; }}
  .note {{ background: #efe6d4; border: 1px solid #c4b59a; padding: 0.8rem 0.9rem; margin: 0.9rem 0 1.2rem; }}
  .voice {{ margin: 0.5rem 0 0.9rem; padding: 0.55rem 0.7rem 0.4rem; border: 1px solid #d7d0c4; background: #fffdf8; }}
  .voice.ice {{ border-color: #6b2a1f; background: #f4ebe4; }}
  audio {{ width: 100%; margin: 0.3rem 0 0.35rem; height: 2.4rem; }}
  .voice p {{ margin: 0.2rem 0 0.35rem; }}
</style>
</head>
<body>
<a class="skip" href="#voices">Skip to the voices</a>
<main>
<h1>AI voice samples</h1>
<p>These are short samples of AI professor voices, about ten seconds each, all reading the same lines. There are {len(ordered)} voices: {n_f} female, {n_m} male{" and " + str(n_o) + " other" if n_o else ""}. {n_br} are British (including Scottish, Welsh and Northern Irish), {n_am} are American{" and " + str(n_ot) + " have another English accent" if n_ot else ""}.</p>
<p>Each voice has a number. Listen to as many as you like, then tell me the numbers you prefer, and I can use those voices for overnight audiobooks.</p>
<div class="note">
<p>Nothing on this page plays by itself. Use the player under each name, or the download link if you would rather save the file.</p>
<p>This page has not been tested on an iPhone or with VoiceOver.</p>
</div>
<nav aria-label="Sections on this page">
<ul>
<li><a href="#ice-age">The voice from your Ice Age sample (Voice {ice["number"]})</a></li>
<li><a href="#female">Female voices</a></li>
<li><a href="#male">Male voices</a></li>
{('<li><a href="#other">Other voices</a></li>' if other else "")}
<li><a href="#credits">Licence and credits</a></li>
</ul>
</nav>
<div id="voices">
<h2 id="ice-age">The voice from your Ice Age sample</h2>
<p>This is Voice {ice["number"]}, the same {esc(ice.get("accent") or "British")} {esc(ice.get("gender") or "voice")} Piper voice that read your Ice Age sample (aru speaker 03). It is listed only here, not again under the {esc(ice.get("gender") or "other")} voices later on this page.</p>
{voice_block(ice, heading="h3")}
{section_block("Female voices", "female", female)}
{section_block("Male voices", "male", male)}
{other_sec}
</div>
<h2 id="credits">Licence and credits</h2>
<p>Every clip on this page was made with openly licensed text-to-speech. No real person's voice was cloned for this sampler. The voices come from official Piper and Kokoro models, trained on public-domain or openly licensed speech datasets.</p>
<p>All the voices read this text:</p>
<p>{esc(TEXT)}</p>
<ul>
{''.join(credit_lines)}
<li>Piper is an open-source text-to-speech engine (rhasspy/piper and OHF-Voice). Kokoro-onnx runs the official Kokoro 82M model.</li>
</ul>
<p>Some voices use a Creative Commons Non-Commercial licence. Those are marked next to the player. They are fine for your own listening and for the audiobooks I make for you, but they should not be used commercially.</p>
<p>Voices that were not included, because the licence was unclear or too restrictive, or because they failed a clarity or naturalness check, are listed in the voices.json file that sits with this page.</p>
<p>Built for Ahsan Ali on 27 November 2026, Europe/London.</p>
</main>
</body>
</html>
"""
    # Clean accidental blank issues from unused function - the page string is fine
    (SITE / "index.html").write_text(page, encoding="utf-8")
    (SITE / ".nojekyll").write_text("")


def main():
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO.mkdir(parents=True, exist_ok=True)
    vctk_info = parse_vctk()
    print(f"VCTK speakers in metadata: {len(vctk_info)}", flush=True)
    cands = list_piper_candidates(vctk_info) + list_kokoro_candidates()
    print(f"candidates: {len(cands)}", flush=True)
    synth_piper(cands)
    synth_kokoro(cands)
    if SCORE_PATH.exists() and os.environ.get("RESCORE") != "1":
        # Re-score if the count does not match current wavs
        results = json.loads(SCORE_PATH.read_text())
        print(f"loaded existing scores for {len(results)} candidates (set RESCORE=1 to redo)", flush=True)
        if len(results) != len(cands):
            print("score count mismatch; re-scoring", flush=True)
            results = score_all(cands)
    else:
        results = score_all(cands)
    selected, dropped = pick(results)
    ordered = assign_order(selected)
    print(f"selected {len(ordered)} voices", flush=True)

    # Encode mp3s
    for r in ordered:
        dest = SITE / r["audio"]
        src = Path(r["wav"])
        if dest.exists() and dest.stat().st_mtime >= src.stat().st_mtime:
            print(f"mp3 exists {dest.name}", flush=True)
            continue
        encode_mp3(src, dest)
        print(f"mp3 {dest.name}", flush=True)

    excluded_run = []
    for r in dropped:
        excluded_run.append({
            "engine": r.get("engine"),
            "model": r.get("model"),
            "speaker": r.get("speaker"),
            "reason": r.get("quality_note") or r.get("error") or "not selected",
            "wer": r.get("wer"),
            "utmos": r.get("utmos"),
        })
    doc = to_voices_json(ordered, excluded_run)
    (ROOT / "voices.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    shutil.copy(ROOT / "voices.json", SITE / "voices.json")
    build_page(ordered)
    print("wrote", ROOT / "voices.json", "and", SITE / "index.html")
    for r in ordered:
        print(f"  Voice {r['number']:2d}: {r['label']}  UTMOS {r.get('utmos',0):.2f} WER {r.get('wer',0):.3f} {r.get('duration',0):.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
