---
title: ACE Music V1 Flash
emoji: 🎵
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Full songs from a description and lyrics, streamed live
models:
  - ACE-Music/ACE-Music-V1-Flash
---

# ACE Music V1 Flash

Write a description of the music and, if you like, the lyrics. The model plans the song, can write a musical score (ABC), then writes the music; you hear it while the rest is still being made, and download the whole song as MP3 or FLAC at the end.

This Space runs on ZeroGPU. The language model runs on the captured-graph PyTorch runtime at 4 bits, and the DiT and the audio decoder in PyTorch, all in the Space's process. The service and the desktop app run the same models; see the [repository](https://github.com/ACE-Music/ACE-Music-V1-Flash) for local installs, vLLM and the full web page.

## Settings

| Variable | Default | |
| --- | --- | --- |
| `HF_TOKEN` (secret) | | A token that can read the model repository while it is private |
| `ACEMUSIC_REPOSITORY` | `ACE-Music/ACE-Music-V1-Flash` | The model repository |
| `ACEMUSIC_LM` | `lm-int4` | The language model folder: `lm`, `lm-int8` or `lm-int4` |
| `ACEMUSIC_LM_BACKEND` | `nanovllm` | `nanovllm`, or `transformers` for the portable baseline |
| `ACEMUSIC_MODELS` | | A local folder with the models, instead of downloading them |

The files of this Space are built from the repository by `python src/tools/build_space.py`; edit them there, not here.
