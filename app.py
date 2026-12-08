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
    ACEMUSIC_SHEETSAGE2  a folder with SheetSage2/ and MERT-v2-FullSong/ for covers
                         (default: downloaded from m-a-p on the hub)
    HF_TOKEN             a token that can read the model repository while it is private

A cover follows a song the visitor uploads: SheetSage2 transcribes it into the score (ABC)
the language model then follows in place of writing its own, as ``acemusic run --cover``
does. Its weights are CC BY-NC 4.0.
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
if ON_SPACE:
    # TorchInductor fails under ZeroGPU's CUDA wrapper ("Handler already registered for
    # _cuda_exchangeDevice") and the decoder would fall back after a failed attempt.
    os.environ.setdefault("ACEMUSIC_COMPILE", "0")
# A Space visitor's song is capped so that one call fits the GPU time it asks for.
LONGEST = 240
DEFAULT_SECONDS = 120
# How long a cancelled song may take to stop: the language model checks at every token, the
# audio models between windows.
CANCEL_SECONDS = 30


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


def sheetsage2_folder() -> Path:
    """SheetSage2 and its MERT-v2 encoder (about 2.8 GB), laid out as docs/COVER.md shows."""
    given = os.environ.get("ACEMUSIC_SHEETSAGE2")
    if given:
        return Path(given)
    from huggingface_hub import snapshot_download

    root = (Path("/data") if os.access("/data", os.W_OK) else HERE) / "models" / "sheetsage2"
    for repository, name in (("m-a-p/SheetSage2", "SheetSage2"), ("m-a-p/MERT-v2-FullSong", "MERT-v2-FullSong")):
        log.info("fetching {} into {}", repository, root / name)
        snapshot_download(repository, local_dir=root / name)
    return root


# SheetSage2's code is written for Transformers 4.45; the music models need 5.x. As in the
# service, it runs in an environment of its own, one process per song. That environment holds
# only the packages whose versions differ and finds every other one (torch, numpy, ...) in
# this interpreter's, which a .pth file appends after its own.
# setuptools as SheetSage2's requirements pin it: pretty_midi 0.2.10 imports pkg_resources,
# which a new environment does not have.
SHEETSAGE2_PACKAGES = ["transformers==4.45.2", "tokenizers==0.20.3", "huggingface-hub==0.36.0", "setuptools==78.1.1"]
RUNNER = Path(acemusic.__file__).parent / "cover" / "sheetsage2_runner.py"


def sheetsage2_python() -> Path:
    """The Python of SheetSage2's environment, created on first use (a few seconds)."""
    import subprocess
    import venv

    env = Path(tempfile.gettempdir()) / "acemusic-sheetsage2-env"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if (env / "ready").is_file():
        return python
    started = time.perf_counter()
    venv.EnvBuilder(with_pip=True, clear=True).create(env)
    purelib = subprocess.run(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    parents = [path for path in sys.path if path.endswith("site-packages")]
    (Path(purelib) / "acemusic-parent.pth").write_text("\n".join(parents) + "\n", encoding="utf-8")
    # pip compares these against every package it sees through the .pth file and reports
    # the intended version differences as conflicts; its output is shown only on failure.
    install = subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
            "--root-user-action=ignore",
            *SHEETSAGE2_PACKAGES,
        ],
        capture_output=True,
        text=True,
    )
    if install.returncode:
        log.error("SheetSage2 environment failed:\n{}", (install.stdout + install.stderr)[-4000:])
        install.check_returncode()
    (env / "ready").write_text("", encoding="utf-8")
    log.info("SheetSage2 environment ready in {:.1f} s: {}", time.perf_counter() - started, env)
    return python


MODELS = model_folder()
SHEETSAGE2 = sheetsage2_folder()
SHEETSAGE2_PYTHON = sheetsage2_python()
EXAMPLES = json.loads((Path(acemusic.__file__).parent / "data" / "examples.json").read_text(encoding="utf-8"))
SONGS = Path(tempfile.gettempdir()) / "acemusic-space"
SONGS.mkdir(parents=True, exist_ok=True)

loaded = None


def audio_seconds(path) -> float | None:
    """The length of an uploaded song, or None when neither reader knows it."""
    try:
        import soundfile

        return soundfile.info(str(path)).duration
    except Exception:
        pass
    import subprocess

    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return float(probe.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def transcribe(path) -> dict:
    """SheetSage2's score of a song: ``{"abc", "warnings", "device", ...}``, from the same
    runner the service uses (``acemusic/cover/sheetsage2_runner.py``)."""
    import subprocess

    from acemusic.host.encoding import child_environment

    with tempfile.TemporaryDirectory(prefix="sheetsage2-") as out:
        result_file = Path(out) / "result.json"
        done = subprocess.run(
            [
                str(SHEETSAGE2_PYTHON),
                str(RUNNER),
                "--root",
                str(SHEETSAGE2),
                "--audio",
                str(path),
                "--out",
                out,
                "--result",
                str(result_file),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=child_environment(),
            timeout=900,
        )
        if done.returncode or not result_file.is_file():
            log.error("SheetSage2 failed ({}):\n{}", done.returncode, done.stderr[-4000:])
            raise gr.Error(f"SheetSage2 could not transcribe this song: {done.stderr.strip()[-300:]}")
        result = json.loads(result_file.read_text(encoding="utf-8"))
    log.info(
        "SheetSage2 on {}: loaded in {} s, transcribed {:.0f} s of audio in {} s",
        result.get("device"),
        result.get("load_seconds"),
        result.get("seconds") or 0,
        result.get("transcribe_seconds"),
    )
    if result.get("abc_error") or not result.get("abc"):
        raise gr.Error(f"SheetSage2 wrote no score for this song: {result.get('abc_error') or 'no ABC'}")
    return result


def models():
    """The models of this GPU process, built on its first song."""
    global loaded
    if loaded is None:
        from runner import Models

        started = time.perf_counter()
        loaded = Models(MODELS, lm=LM, lm_backend=LM_BACKEND)
        log.info("models loaded in {:.1f} s", time.perf_counter() - started)
    return loaded


def gpu_seconds(caption, lyrics, seconds, seed, score, cover=None, *_):
    """The GPU time a song asks for, kept close to what it takes: ZeroGPU refuses a call that
    asks for more than the visitor's quota has left (a free account's 5 minutes a day are
    checked at 1.5 times the request). On ZeroGPU a 60 s song took 22 s on a new GPU
    process (15 s to load the models, 13 s to make it) and 11 s on one that had them, about
    0.2 s per second of music; a score adds up to 8192 tokens at about 230 tok/s. A cover adds
    SheetSage2: 8 s to load and about 0.3 s per second of the song on an RTX 3080."""
    if cover:
        seconds = min(audio_seconds(cover) or LONGEST, LONGEST)
        return int(min(300, 40 + 0.45 * seconds))
    seconds = float(seconds or DEFAULT_SECONDS)
    return int(min(300, 25 + 0.3 * seconds + (40 if score else 0)))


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
def compose(caption, lyrics, seconds, seed, score, cover=None):
    """Make one song and stream it: yields (stream chunk, status, plan, score, song folder).

    With ``cover`` (an uploaded song), SheetSage2 writes the score first and the new song
    follows it, as long as the original up to LONGEST seconds. The listening master is
    written afterwards by ``master``, outside the GPU call."""
    given = None
    if cover:
        length = audio_seconds(cover)
        if not length:
            raise gr.Error("This file could not be read as audio")
        yield None, "Transcribing the song into a score (SheetSage2)…", "", "", None, None
        given = transcribe(cover)["abc"]
        seconds = min(length, LONGEST)
        yield None, f"Score written; the cover will be {seconds:.0f} s long", "", given, None, None
    try:
        options = validate_options(
            dict(
                caption=caption,
                lyrics=lyrics,
                duration=seconds,
                max_duration=LONGEST,
                seed=None if seed is None or int(seed) < 0 else int(seed),
                abc=bool(score),
                score=given,
                music=True,
                fixed_window=True,
                streaming=True,
            )
        )
    except ValueError as error:
        raise gr.Error(str(error)) from error
    yield None, "Loading the models…" if loaded is None else "Starting…", "", given or "", None, None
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
    try:
        sent = 0
        seen = 0
        plan = ""
        abc = given or ""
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
    finally:
        if worker.is_alive():
            # The generator was closed: the visitor left, and ZeroGPU closes it in the GPU
            # process, which it keeps for the next call. Stop the song before this call
            # ends, so that it never runs beside the next song on the same models.
            session.request_cancel()
            worker.join(timeout=CANCEL_SECONDS)
            log.info(
                "song {} cancelled: the page closed; {}",
                session.id[:8],
                "it stopped" if not worker.is_alive() else f"still running after {CANCEL_SECONDS} s",
            )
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
# Three columns across the window's width: the description and settings with Create, the
# lyrics, and the song. Every height is fixed, not taken from the window: on a Space the page
# sits in an iframe that grows with its content, so 100vh is the page's own height there. The
# whole form stays under 500 px, which fits a laptop screen below the Space's own header.
CSS = """
:root, .dark { --signal:#2f5bff }
.gradio-container { max-width:1680px !important; width:100% !important; margin:0 auto !important; padding:12px 24px !important }
#title { margin:0 0 2px }
#title h1 { display:inline; font-size:22px; font-weight:700; letter-spacing:-.01em; margin:0 14px 0 0 }
#title p { display:inline; color:#8e8e8e; margin:0 }
.panel { background:#131313 !important; border:0 !important; border-radius:24px !important; padding:14px !important; gap:10px !important }
#compose { background:#2f5bff !important; color:#fff !important; font-weight:600; border-radius:999px !important; min-height:44px }
#examples { align-items:center; gap:8px; flex-wrap:nowrap !important }
#examples-label { flex:1 1 0 !important; color:#8e8e8e; min-width:0 !important }
#examples-label p { margin:0; white-space:nowrap }
#caption textarea { height:108px !important; overflow-y:auto !important }
#lyrics textarea { height:262px !important; overflow-y:auto !important }
#cover .upload-container .wrap { min-height:112px !important; height:112px !important }
#status { color:#8e8e8e; font-variant-numeric:tabular-nums; min-height:20px }
@media (max-width: 720px) {
  .gradio-container { padding:10px !important }
  #title p { display:block; margin-top:2px }
  #examples { flex-wrap:wrap !important }
  #examples-label { flex:1 1 100% !important }
  #lyrics textarea { height:300px !important }
}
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
        "# ACE Music V1 Flash\nFull songs from a description and lyrics, streamed while they are made. "
        "Upload a song to cover it: the cover keeps its melody and chords.",
        elem_id="title",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=300, elem_classes="panel"):
            with gr.Row(elem_id="examples"):
                gr.Markdown("**Examples**", elem_id="examples-label")
                language = gr.Dropdown(
                    LANGUAGES,
                    value="en",
                    label="Example language",
                    show_label=False,
                    container=False,
                    scale=0,
                    min_width=90,
                )
                shuffle = gr.Button("🎲 Another", size="sm", scale=0, min_width=110)
            caption = gr.Textbox(label="Description", value=first[0], lines=6, max_lines=6, elem_id="caption")
            with gr.Row():
                seconds = gr.Slider(
                    30, LONGEST, value=DEFAULT_SECONDS, step=10, label="Length (seconds)", scale=3, min_width=170
                )
                seed = gr.Number(value=-1, precision=0, label="Seed (−1: random)", scale=2, min_width=140)
            score = gr.Checkbox(value=False, label="Write a score (ABC) first: slower")
            go = gr.Button("Create", variant="primary", elem_id="compose")
        with gr.Column(scale=4, min_width=300, elem_classes="panel"):
            cover = gr.Audio(
                label="Cover a song (optional)",
                sources=["upload"],
                type="filepath",
                elem_id="cover",
            )
            lyrics = gr.Textbox(
                label="Lyrics",
                value=first[1],
                lines=17,
                max_lines=17,
                elem_id="lyrics",
                placeholder="[Verse]\n…\n\nLeave empty, or write [Instrumental], for a song without words.",
            )
        with gr.Column(scale=4, min_width=300, elem_classes="panel"):
            player = gr.Audio(label="Listening", streaming=True, autoplay=True, interactive=False)
            status = gr.Markdown(elem_id="status")
            plan = gr.Textbox(label="Plan", interactive=False)
            file = gr.File(label="Download (MP3, FLAC)", file_count="multiple", interactive=False, height=96)
            with gr.Accordion("Score (ABC)", open=False):
                abc = gr.Code(show_label=False, language=None, interactive=False, lines=12, max_lines=12)
    shuffle.click(example, language, [caption, lyrics])
    song = gr.State()
    go.click(
        compose,
        [caption, lyrics, seconds, seed, score, cover],
        [player, status, plan, abc, file, song],
        concurrency_limit=1,
    ).then(master, song, [file, status])

demo.queue(max_size=20)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, ssr_mode=False)
