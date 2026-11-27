# AI voice sampler

Short samples of openly licensed male and female professor voices, made so Ahsan Ali can pick favourites for later overnight AI-voice audiobooks.

The live page is at: https://ahsantheman55-blip.github.io/ai-voice-sampler/

Each clip is about ten seconds long and reads the same two sentences in English. Voice 1 is the British male Piper voice (en_GB-aru-medium, speaker 03) used for the Ice Age sample.

## Rebuild

Voices are synthesised with Piper and Kokoro, then scored with Whisper (clarity) and UTMOS (naturalness). The generation script and the chosen-voice list live in this folder:

```
/workspace/tts/venv/bin/python /workspace/ai-voice-sampler/tools/generate_samples.py
```

`voices.json` records, for every selected voice, the number, engine, model, speaker, gender, accent and licence, so a chosen voice can be used later for a full audiobook. Voices that were excluded, and why, are listed in the same file.

Models are stored under `/workspace/tts/voices` and `/workspace/tts/kokoro`.
