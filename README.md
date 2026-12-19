<div align="center">

# 🎵 ACE Music V1 Flash

**Describe the music, add lyrics, get a full song, streamed in real time.**
The model plans the song, writes a musical score (ABC) when needed, then generates the audio. You can listen while the rest is still being made.

[![Open in Colab](https://img.shields.io/badge/Open%20in-Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/ayanami-igpu/acemusic/blob/main/acemusic_colab.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-F97316?style=flat-square&logo=gradio&logoColor=white)](#)

</div>

---

## ✨ Features

- **Streaming Studio**: live playback while the song is generated, cancellation, session history and search, reference upload/recording, plan and score views, MP3 / FLAC download.
- **Covers**: upload a song and the new one keeps its melody and chords (up to 240 s). Transcription by [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) (CC BY-NC 4.0, **non-commercial use only**).
- **Workflow canvas**: a starter graph `description + lyrics → ACE Music → song` using the reusable `ace_music_compose` operator.
- **API**: the `compose` endpoint returns the final MP3/FLAC.

## 🚀 Run on Google Colab

1. Click the **Open in Google Colab** badge above.
2. Switch the runtime to **GPU**. T4 works too: GPUs without native bfloat16 are detected automatically and run in float16 with the Transformers language model (slower than L4 / A100). Set `ACEMUSIC_HALF=0` / `1` to override.
3. *(Optional)* Add an `HF_TOKEN` secret in the 🔑 **Secrets** tab if the model repository is private or gated.
4. Run the two cells top to bottom. The second cell prints a public URL; open `/studio` on it.

If something fails, check `/content/app.log` (see the optional log cell).

## 💻 Run locally

```bash
git clone https://github.com/ayanami-igpu/acemusic.git
cd acemusic
sudo apt install ffmpeg        # or the equivalent for your OS
pip install -r requirements.txt
python app.py                  # http://localhost:7860
```

Models are downloaded from Hugging Face on first start.

## 🌐 Routes

| Path | Description |
| --- | --- |
| `/` | Landing page with composer |
| `/studio` | Streaming Studio (`studio_stream` v2 over SSE, Web Audio playback) |
| `/workflow` | Workflow canvas |

## ⚙️ Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `HF_TOKEN` | | Token that can read the model repository while it is private |
| `ACEMUSIC_REPOSITORY` | `ACE-Music/ACE-Music-V1-Flash` | Model repository |
| `ACEMUSIC_LM` | `lm-int4` | Language model folder: `lm`, `lm-int8` or `lm-int4` |
| `ACEMUSIC_LM_BACKEND` | `nanovllm` | `nanovllm`, or `transformers` for the portable baseline |
| `ACEMUSIC_MODELS` | | Local folder with the models, instead of downloading them |
| `ACEMUSIC_SHEETSAGE2` | | Local folder with `SheetSage2/` and `MERT-v2-FullSong/`, instead of downloading them |
| `ACEMUSIC_EMBED_HOSTS` | `acemusic.ai` | Comma-separated sites (with subdomains) whose pages embed this one without its header, footer and badge |
| `ACEMUSIC_HALF` | auto | `1` forces float16 (default on GPUs older than Ampere, such as the T4), `0` keeps bfloat16 |
| `PORT` | `7860` | Server port |

## 🧩 Project layout

```
app.py                 Gradio Server, Studio and Workflow
runner.py              Model loading and execution
acemusic/              ACE Music runtime (LM, DiT, audio decoder, cover)
studio*.html / .js     Studio frontend
workflow.*             Workflow canvas
acemusic_colab.ipynb   Colab notebook
```

## 🔌 Embedding

```html
<iframe src="https://akhaliq-flash-demo.hf.space/" style="width:100%;height:1100px;border:0" allow="autoplay"></iframe>
```

When embedded by a site listed in `ACEMUSIC_EMBED_HOSTS`, the header, Gradio footer and Hugging Face badge are hidden. Any other site, and huggingface.co, shows all of them. Styles stay inside the container (names start with `ace-`) and nothing is set on the embedding page's `<body>` or `:root`.

On ZeroGPU, a signed-in visitor's GPU time counts against their Hugging Face account; anonymous visitors share the smaller allowance of their IP address.

## 📝 Notes

- On the Space, the language model runs on the captured-graph PyTorch runtime at 4 bits, and the DiT and audio decoder run in PyTorch. SheetSage2 needs Transformers 4.45, so it runs in a separate environment that is created the first time a cover is requested.
- The current DiT checkpoint has 18 `refiner_*` tensors with no forward pass in the published runtime. `acemusic/backend/pytorch/dit.py` ignores exactly those known keys with a warning and keeps strict loading for every other tensor.
- The Server/Studio/Workflow integration lives in `app.py`, `studio.html`, `studio_pro.html`, `workflow.html` and `workflow.json`. The `acemusic/` runtime comes from the official [Flash implementation](https://github.com/ACE-Music/ACE-Music-V1-Flash).
