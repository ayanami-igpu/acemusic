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
from acemusic.audio_output import committed_pcm, write_audio  # noqa: E402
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
    """The GPU time a song asks for. On ZeroGPU a 60 s song took 22 s: 15 s to load the
    models (every call is a new process) and 13 s to make it. The request keeps twice that
    for a busy card and a first call that still compiles its kernels, plus a minute for a score."""
    seconds = float(seconds or DEFAULT_SECONDS)
    return int(min(300, 40 + 0.4 * seconds + (60 if score else 0)))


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
    """Make one song and stream it: yields (stream chunk, status, plan, score, song folder).

    The listening master is written afterwards by ``master``, outside the GPU call."""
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
    yield None, "Loading the models…" if loaded is None else "Starting…", "", "", None, None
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
            # Plain 16-bit samples: the master's loudness and soft clip need the whole song.
            chunk = (SAMPLE_RATE, (np.clip(audio[sent:], -1, 1) * 32767).astype(np.int16))
            sent = len(audio)
        if chunk is not None or events:
            yield chunk, f"{status} {sent / SAMPLE_RATE:.0f} s", plan, abc, None, None
        if finished:
            break
        time.sleep(0.25)
    worker.join()
    if failure or session.status != "complete":
        message = str(failure[0]) if failure else next(
            (event.get("message", "") for event in reversed(session.events) if event["event"] == "error"), ""
        )
        raise gr.Error(f"The song stopped: {message or session.status}")
    seconds = session.timeline.committed / SAMPLE_RATE
    yield None, f"Writing the file: {seconds:.0f} s, seed {options['seed']}…", plan, abc, None, str(session.directory)


def master(song):
    """The downloads, with the service's loudness and soft clip, written on the CPU: a
    constant 320 kbit/s MP3 (about 2.4 MB a minute) and a 24-bit FLAC (about 11 MB a minute)."""
    if not song:
        return None, gr.skip()
    folder = Path(song)
    seed = json.loads((folder / "events.jsonl").read_text(encoding="utf-8").splitlines()[0]).get("seed", "")
    audio = np.asarray(committed_pcm(folder / "audio.f32"))
    paths = []
    for kind in ("mp3", "flac"):
        path = folder / f"acemusic-{seed}.{kind}"
        write_audio(audio, path, kind)
        paths.append(str(path))
    return paths, f"Done: {len(audio) / SAMPLE_RATE:.0f} s, seed {seed}"


def example(language):
    """A random description and lyrics from the examples, in a language or any."""
    pool = [item for item in EXAMPLES if language in ("any", item["language"])] or EXAMPLES
    item = random.choice(pool)
    return item["caption"], item["lyrics"]


LANGUAGES = ["any", *sorted({item["language"] for item in EXAMPLES})]

# The look of the web page (src/web/style.css): a black ground, dark rounded panels, one blue.
# The page uses the window's width: composing on the left, the song on the right, so the
# description, the lyrics, the settings, Create and the player all fit the first screen.
CSS = """
:root, .dark { --signal:#2f5bff }
.gradio-container { max-width:1680px !important; width:100% !important; margin:0 auto !important; padding:14px 28px !important }
#title { margin:0 0 4px }
#title h1 { display:inline; font-size:22px; font-weight:700; letter-spacing:-.01em; margin:0 14px 0 0 }
#title p { display:inline; color:#8e8e8e; margin:0 }
.panel { background:#131313 !important; border:0 !important; border-radius:24px !important; padding:16px !important; gap:12px !important }
#compose { background:#2f5bff !important; color:#fff !important; font-weight:600; border-radius:999px !important; min-height:44px }
#examples { align-items:center; gap:10px; flex-wrap:nowrap !important }
#examples-label { flex:1 1 0 !important; color:#8e8e8e }
#examples-label p { margin:0 }
/* The lyrics take what the window's height leaves, so Create stays on the first screen. */
#lyrics textarea { height:max(160px, calc(100vh - 500px)) !important; overflow-y:auto !important }
@media (max-width: 720px) {
  .gradio-container { padding:10px 10px !important }
  #title p { display:block; margin-top:2px }
  #examples { flex-wrap:wrap !important }
  #examples-label { flex:1 1 100% !important }
  #lyrics textarea { height:300px !important }
}
#settings { align-items:stretch }
#status { color:#8e8e8e; font-variant-numeric:tabular-nums; min-height:22px }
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

with gr.Blocks(title="ACE Music V1 Flash", fill_width=True) as demo:
    gr.Markdown(
        "# ACE Music V1 Flash\nFull songs from a description and lyrics, streamed while they are made.",
        elem_id="title",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=6, elem_classes="panel"):
            with gr.Row(elem_id="examples"):
                gr.Markdown("**Start from an example**", elem_id="examples-label")
                language = gr.Dropdown(
                    LANGUAGES,
                    value="en",
                    label="Example language",
                    show_label=False,
                    container=False,
                    scale=0,
                    min_width=110,
                )
                shuffle = gr.Button("🎲 Another example", size="sm", scale=0, min_width=170, elem_id="shuffle")
            caption = gr.Textbox(label="Description", value=first[0], lines=3, max_lines=3)
            lyrics = gr.Textbox(
                label="Lyrics",
                value=first[1],
                lines=6,
                max_lines=60,
                elem_id="lyrics",
                placeholder="[Verse]\n…\n\nLeave empty, or write [Instrumental], for a song without words.",
            )
            with gr.Row(elem_id="settings"):
                seconds = gr.Slider(
                    30, LONGEST, value=DEFAULT_SECONDS, step=10, label="Length (seconds)", scale=3, min_width=240
                )
                seed = gr.Number(value=-1, precision=0, label="Seed (−1: random)", scale=1, min_width=150)
                score = gr.Checkbox(value=False, label="Score (ABC) first, slower", scale=2, min_width=230)
            go = gr.Button("Create", variant="primary", elem_id="compose")
        with gr.Column(scale=5, elem_classes="panel"):
            player = gr.Audio(label="Listening", streaming=True, autoplay=True, interactive=False)
            status = gr.Markdown(elem_id="status")
            plan = gr.Textbox(label="Plan", interactive=False)
            file = gr.File(label="Download (MP3, FLAC)", file_count="multiple", interactive=False, height=120)
            abc = gr.Code(label="Score (ABC)", language=None, interactive=False, lines=10, max_lines=10)
    shuffle.click(example, language, [caption, lyrics])
    song = gr.State()
    go.click(
        compose,
        [caption, lyrics, seconds, seed, score],
        [player, status, plan, abc, file, song],
        concurrency_limit=1,
    ).then(master, song, [file, status])

demo.queue(max_size=20)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, ssr_mode=False)
