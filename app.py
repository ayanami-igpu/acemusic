"""ACE Music V1 Flash on a Hugging Face Space.

A song streams while it is made: the language model writes a plan, an optional musical score
and the music tokens; the DiT and the audio decoder render each window as its tokens arrive.
The models run in this process (``runner.py``). On ZeroGPU the GPU belongs to this process
only inside ``compose``, so the models are built there, on the first song of each GPU call.

Environment:
    ACEMUSIC_MODELS      a folder with lm*/, dit/ and decoder/ (default: downloaded from the hub)
    ACEMUSIC_REPOSITORY  the model repository (default ACE-Music/ACE-Music-V1-Flash)
    ACEMUSIC_LM          the language model folder (default lm-int4)
    ACEMUSIC_LM_BACKEND  nanovllm (default) or transformers
    HF_TOKEN             a token that can read the model repository while it is private
"""

import json
import os
from pathlib import Path
import random
import sys
import tempfile
from threading import Thread
import time

# On ZeroGPU, spaces has to come before torch: it replaces CUDA outside decorated calls.
try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import acemusic  # noqa: E402
from acemusic.audio_output import committed_pcm, processed_range, write_audio  # noqa: E402
from acemusic.host.logging_setup import configure, get_logger  # noqa: E402
from acemusic.options import validate_options  # noqa: E402
from acemusic.session import Session  # noqa: E402
from acemusic.timeline import SAMPLE_RATE  # noqa: E402

configure("space")
log = get_logger("space")

REPOSITORY = os.environ.get("ACEMUSIC_REPOSITORY", "ACE-Music/ACE-Music-V1-Flash")
LM = os.environ.get("ACEMUSIC_LM", "lm-int4")
LM_BACKEND = os.environ.get("ACEMUSIC_LM_BACKEND", "nanovllm")
ON_SPACE = os.environ.get("SPACE_ID") is not None
# A Space visitor's song is capped so that one call fits the GPU time it asks for.
LONGEST = 240
DEFAULT_SECONDS = 120


def model_folder() -> Path:
    """The model files, downloaded once: into persistent storage when the Space has it."""
    given = os.environ.get("ACEMUSIC_MODELS")
    if given:
        return Path(given)
    from huggingface_hub import snapshot_download

    root = Path("/data") if os.access("/data", os.W_OK) else HERE
    target = root / "models" / REPOSITORY.split("/")[-1]
    log.info("fetching {} ({}, dit, decoder) into {}", REPOSITORY, LM, target)
    snapshot_download(REPOSITORY, local_dir=target, allow_patterns=[f"{LM}/*", f"{LM}/**", "dit/**", "decoder/*"])
    return target


MODELS = model_folder()
EXAMPLES = json.loads((Path(acemusic.__file__).parent / "data" / "examples.json").read_text(encoding="utf-8"))
SONGS = Path(tempfile.gettempdir()) / "acemusic-space"
SONGS.mkdir(parents=True, exist_ok=True)

loaded = None


def models():
    """The models of this GPU process, built on its first song."""
    global loaded
    if loaded is None:
        from runner import Models

        started = time.perf_counter()
        loaded = Models(MODELS, lm=LM, lm_backend=LM_BACKEND)
        log.info("models loaded in {:.1f} s", time.perf_counter() - started)
    return loaded


def gpu_seconds(caption, lyrics, seconds, seed, score, *_):
    """The GPU time a song asks for: loading, the plan, the optional score, then about
    0.6 s of work per second of music, which leaves room on a busy card."""
    seconds = float(seconds or DEFAULT_SECONDS)
    return int(min(300, 45 + 0.6 * seconds + (60 if score else 0)))


def gpu(function):
    if spaces is None:
        return function
    return spaces.GPU(duration=gpu_seconds)(function)


def describe(metadata):
    """The plan's musical facts, in one line."""
    if not metadata:
        return ""
    facts = [
        f"{metadata['bpm']} BPM" if metadata.get("bpm") else None,
        metadata.get("keyscale"),
        metadata.get("timesignature") and f"{metadata['timesignature']}/4",
        metadata.get("duration") and f"{float(metadata['duration']):.0f} s",
        metadata.get("language"),
    ]
    return " · ".join(str(fact) for fact in facts if fact)


@gpu
def compose(caption, lyrics, seconds, seed, score):
    """Make one song and stream it: yields (stream chunk, status, plan, score, file)."""
    try:
        options = validate_options(
            dict(
                caption=caption,
                lyrics=lyrics,
                duration=seconds,
                max_duration=LONGEST,
                seed=None if seed is None or int(seed) < 0 else int(seed),
                abc=bool(score),
                music=True,
                fixed_window=True,
                streaming=True,
            )
        )
    except ValueError as error:
        raise gr.Error(str(error)) from error
    yield None, "Loading the models…" if loaded is None else "Starting…", "", "", None
    from runner import InProcessPipeline

    session = Session(SONGS, options)
    pipeline = InProcessPipeline(models(), session.directory / "logs")
    failure = []

    def run():
        try:
            pipeline.run(session)
        except Exception as error:
            failure.append(error)
        finally:
            pipeline.close()

    worker = Thread(target=run, name="acemusic-song", daemon=True)
    worker.start()
    sent = 0
    seen = 0
    plan = ""
    abc = ""
    status = "Writing the plan…"
    while True:
        finished = not worker.is_alive()
        with session.lock:
            events = session.events[seen:]
            seen += len(events)
        for event in events:
            kind = event["event"]
            if kind in ("metadata", "metadata_preview"):
                plan = describe(event.get("metadata")) or plan
                status = "Writing the score…" if options["abc"] else "Writing the music…"
            elif kind == "abc":
                abc = event.get("text", abc)
            elif kind == "stage_end" and event.get("stage") == "abc":
                status = "Writing the music…"
            elif kind == "first_pcm":
                status = "Playing while the rest is made…"
        audio = committed_pcm(session.pcm)
        chunk = None
        if len(audio) > sent:
            chunk = (SAMPLE_RATE, np.asarray(processed_range(audio, sent, len(audio), 1.0)))
            sent = len(audio)
        if chunk is not None or events:
            yield chunk, f"{status} {sent / SAMPLE_RATE:.0f} s", plan, abc, None
        if finished:
            break
        time.sleep(0.25)
    worker.join()
    if failure or session.status != "complete":
        message = str(failure[0]) if failure else next(
            (event.get("message", "") for event in reversed(session.events) if event["event"] == "error"), ""
        )
        raise gr.Error(f"The song stopped: {message or session.status}")
    audio = committed_pcm(session.pcm)
    path = session.directory / f"acemusic-{options['seed']}.flac"
    write_audio(np.asarray(audio), path, "flac")
    yield None, f"Done: {len(audio) / SAMPLE_RATE:.0f} s, seed {options['seed']}", plan, abc, str(path)


def example(language):
    """A random description and lyrics from the examples, in a language or any."""
    pool = [item for item in EXAMPLES if language in ("any", item["language"])] or EXAMPLES
    item = random.choice(pool)
    return item["caption"], item["lyrics"]


LANGUAGES = ["any", *sorted({item["language"] for item in EXAMPLES})]

# The look of the web page (src/web/style.css): a black ground, dark rounded panels, one blue.
CSS = """
:root, .dark { --signal:#2f5bff }
.gradio-container { max-width:1180px !important; margin:auto }
#title h1 { font-size:26px; font-weight:700; letter-spacing:-.01em; margin-bottom:2px }
#title p { color:#8e8e8e; margin:0 }
.panel { background:#131313 !important; border:0 !important; border-radius:24px !important; padding:18px !important }
#compose { background:#2f5bff !important; color:#fff !important; font-weight:600; border-radius:999px !important }
#status { color:#8e8e8e; font-variant-numeric:tabular-nums }
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.neutral,
    radius_size=gr.themes.sizes.radius_lg,
    font=["Avenir Next", "Segoe UI", "PingFang SC", "Microsoft YaHei", "sans-serif"],
).set(
    body_background_fill="#050505",
    body_background_fill_dark="#050505",
    block_background_fill="#131313",
    block_background_fill_dark="#131313",
    input_background_fill="#000000",
    input_background_fill_dark="#000000",
    border_color_primary="#2b2b2b",
    border_color_primary_dark="#2b2b2b",
    body_text_color="#f6f6f6",
    body_text_color_dark="#f6f6f6",
    button_primary_background_fill="#2f5bff",
    button_primary_background_fill_dark="#2f5bff",
    button_primary_background_fill_hover="#4a70ff",
    button_primary_background_fill_hover_dark="#4a70ff",
)

first = example("en")

with gr.Blocks(title="ACE Music V1 Flash") as demo:
    gr.Markdown(
        "# ACE Music V1 Flash\nFull songs from a description and lyrics, streamed while they are made.",
        elem_id="title",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes="panel"):
            caption = gr.Textbox(label="Description", value=first[0], lines=4, max_lines=8)
            lyrics = gr.Textbox(
                label="Lyrics",
                value=first[1],
                lines=12,
                max_lines=24,
                placeholder="[Verse]\n…\n\nLeave empty, or write [Instrumental], for a song without words.",
            )
            with gr.Row():
                language = gr.Dropdown(LANGUAGES, value="en", label="Example language", scale=2)
                shuffle = gr.Button("🎲 Another example", scale=1)
            with gr.Row():
                seconds = gr.Slider(30, LONGEST, value=DEFAULT_SECONDS, step=10, label="Length (seconds)")
                seed = gr.Number(value=-1, precision=0, label="Seed (-1: random)")
            score = gr.Checkbox(value=False, label="Write a musical score (ABC) before the music: slower")
            go = gr.Button("Create", variant="primary", elem_id="compose")
        with gr.Column(scale=4, elem_classes="panel"):
            player = gr.Audio(label="Listening", streaming=True, autoplay=True, interactive=False)
            status = gr.Markdown(elem_id="status")
            plan = gr.Textbox(label="Plan", interactive=False)
            file = gr.File(label="Download (FLAC)", interactive=False)
            abc = gr.Code(label="Score (ABC)", language=None, interactive=False, lines=8)
    shuffle.click(example, language, [caption, lyrics])
    go.click(
        compose,
        [caption, lyrics, seconds, seed, score],
        [player, status, plan, abc, file],
        concurrency_limit=1,
    )

demo.queue(max_size=20)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, ssr_mode=False)
