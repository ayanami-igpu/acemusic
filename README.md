---
title: ACE-Music V1 Flash
emoji: 🎧
colorFrom: purple
colorTo: pink
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Try the best open-source music model in the world
models:
  - ACE-Music/ACE-Music-V1-Flash
tags:
  - music
  - text-to-music
---

# ACE-Music V1 Flash

Make a song in a few taps. Pick a **genre**, a **mood**, a few **instruments**, the **vocals** and a **length** — or just type an idea. An LLM writes the title, the style description and the lyrics, then [ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) produces the song, which you hear while the rest is still being made. Download the MP3 at the end, and share it with the community feed.

## How it works

| Step | Where | What |
| --- | --- | --- |
| `write_song` | CPU, [HF inference router](https://huggingface.co/docs/inference-providers) | The visitor's picks become `{title, caption, lyrics}` (lyrics the visitor wrote are kept). Without `HF_TOKEN` the brief is used as the caption. |
| `make_song` | ZeroGPU | ACE-Music-V1-Flash plans and writes the song; the DiT and decoder render it window by window and the PCM streams to the page over SSE (Web Audio). The MP3 is mastered on the CPU afterwards. |
| `community` | CPU | Shared songs, read once from the bucket and kept in memory. |
| `create_song` | ZeroGPU | One call for agents: description → lyrics + song → MP3 link. |

The Space is also an **MCP server** at `/gradio_api/mcp/`, with two tools: `create_song` and `community`.

The page is a single `index.html` served by `gr.Server`; the `acemusic/` runtime and `runner.py` are the official Flash implementation, unchanged.

## Community bucket

Shared songs go to `/data/songs/<id>/{song.mp3, meta.json}` and are served at `/songs/<id>.mp3`. Each one has its own page at **`/song/<id>`** (`song.html`): player, download, the visitor's prompt, the style sent to the model, lyrics and settings (length, tempo and key, vocals, language, seed, date), with link previews (Open Graph) and a *Remix this prompt* button that opens `/?prompt=…` prefilled. A song made with Share off can still be published from its Share button. Mount a [Storage Bucket](https://huggingface.co/docs/hub/storage-buckets) as a volume at `/data` in the Space settings. Without a writable `/data`, songs are kept in `./songs` (lost on restart).

## Settings

| Variable | Default | |
| --- | --- | --- |
| `HF_TOKEN` (secret) | | Inference router (lyrics), and the model while it is private |
| `ACEJAM_LLM` | `openai/gpt-oss-120b:groq` | The router model that writes the lyrics |
| `ACEJAM_SONGS_DIR` | `/data/songs` | Where shared songs are written |
| `ACEMUSIC_LM` | `lm-int4` | `lm`, `lm-int8` or `lm-int4` |
| `ACEMUSIC_LM_BACKEND` | `nanovllm` | or `transformers` |
| `ACEMUSIC_MODELS` | | A local folder with the models instead of the Hub cache |

## Local development

The page can be worked on without a GPU: `ACEJAM_FAKE=1` streams a synthesized placeholder song through the same API.

```bash
ACEJAM_FAKE=1 python app.py
```
