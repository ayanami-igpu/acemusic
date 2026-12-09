---
title: ACE Music V1 Flash
emoji: 🎵
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
hf_oauth: true
hf_oauth_expiration_minutes: 43200
hf_oauth_scopes:
  - inference-api
pinned: false
short_description: Full songs from a description and lyrics, streamed live
models:
  - ACE-Music/ACE-Music-V1-Flash
  - m-a-p/SheetSage2
  - m-a-p/MERT-v2-FullSong
tags:
  - ml-intern
---

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Enable%20ZeroGPU%20for%20akhaliq%2Fflash-demo" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Enable ZeroGPU ›</a><a href="https://hf.co/chat?mode=ml-intern&prompt=Help%20me%20configure%20HF_TOKEN%20for%20akhaliq%2Fflash-demo" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Add model token ›</a></div>

# ACE Music V1 Flash

Write a description of the music and, if you like, the lyrics. The model plans the song, can write a musical score (ABC), then writes the music; you hear it while the rest is still being made, and download the whole song as MP3 or FLAC at the end.

## Studio + Workflow

- **`/` — Landing:** an ACE Music-inspired spectral hero and glass composer. Add a description, lyrics, or an uploaded/recorded reference, then continue into the live Studio.
- **`/studio` — Streaming Studio:** a bespoke HTML/CSS/JavaScript application served directly by Gradio Server, with no mounted Gradio components. Its `studio_stream` v2 API sends status, plan, ABC and base64 stereo PCM over SSE; Web Audio schedules the chunks for live playback. It includes advanced settings, cooperative cancellation, real browser-session history, search, reference upload/recording, plan/score views, and MP3/FLAC downloads.
- **`/workflow` — Workflow canvas:** a starter description + lyrics → ACE Music → song graph using the reusable `ace_music_compose` operator. Workflow returns the finished MP3.
- **API:** the Gradio Server also exposes `compose` for final MP3/FLAC output. All interfaces consume the same `compose` generator and `master` post-processing path.

**Covers**: upload a song and the new one keeps its melody and chords. [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) transcribes the song into a score, the model plans the cover from your description and follows that score, and the cover is as long as the original (up to 240 s). SheetSage2's weights are CC BY-NC 4.0: covers are for non-commercial use.

This Space runs on ZeroGPU. The language model runs on the captured-graph PyTorch runtime at 4 bits, and the DiT and the audio decoder in PyTorch, all in the Space's process. SheetSage2 needs Transformers 4.45, so it runs in a small environment of its own (created at start-up) through the service's own runner, `acemusic/cover/sheetsage2_runner.py`. The service and the desktop app run the same models; see the [repository](https://github.com/ACE-Music/ACE-Music-V1-Flash) for local installs, vLLM and the full web page.

## Settings

| Variable | Default | |
| --- | --- | --- |
| `HF_TOKEN` (secret) | | A token that can read the model repository while it is private |
| `ACEMUSIC_REPOSITORY` | `ACE-Music/ACE-Music-V1-Flash` | The model repository |
| `ACEMUSIC_LM` | `lm-int4` | The language model folder: `lm`, `lm-int8` or `lm-int4` |
| `ACEMUSIC_LM_BACKEND` | `nanovllm` | `nanovllm`, or `transformers` for the portable baseline |
| `ACEMUSIC_MODELS` | | A local folder with the models, instead of downloading them |
| `ACEMUSIC_SHEETSAGE2` | | A local folder with `SheetSage2/` and `MERT-v2-FullSong/`, instead of downloading them |
| `ACEMUSIC_EMBED_HOSTS` | `acemusic.ai` | Comma-separated sites (with their subdomains) whose pages embed this one without its header, footer and badge |

## Embedding

acemusic.ai's demo page embeds this one, as an iframe or a Gradio web component:

```html
<iframe src="https://akhaliq-flash-demo.hf.space/" style="width:100%;height:1100px;border:0" allow="autoplay"></iframe>
```

Embedded by a page of `ACEMUSIC_EMBED_HOSTS`, it leaves out its header with the link to acemusic.ai, Gradio's footer and, in a frame, the badge Hugging Face adds to a Space opened at its own address. It tells from the frame's parent (`location.ancestorOrigins`, or the referrer in a browser without it) or, as a web component, from the page it runs in. Embedded by any other site, and on huggingface.co, it shows all of them. Its styles stay inside Gradio's container: names start with `ace-`, and nothing is set on the embedding page's `<body>` or `:root`.

ZeroGPU counts a visitor's GPU time against their Hugging Face account when they are signed in on huggingface.co. Embedded elsewhere, visitors are usually anonymous and share the smaller allowance of their IP address.

The custom Server/Studio/Workflow integration lives in `app.py`, `studio.html`, `studio_pro.html`, `workflow.html`, and `workflow.json`. The underlying `acemusic/` runtime is from the official Flash implementation.

Compatibility note: the published runtime has no forward pass for 18 `refiner_*` tensors in the current DiT checkpoint. `acemusic/backend/pytorch/dit.py` ignores exactly those known keys with a warning and retains strict loading for every other tensor.
