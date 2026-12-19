"""ACE Music V1 Flash — Gradio Server, streaming Studio and Workflow canvas.

Routes:
  /         custom landing page (studio.html), with prompt/reference handoff
  /studio   streaming Gradio Blocks composer
  /workflow reusable ACE Music Workflow operator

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

import base64
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from threading import Lock, Thread
import time

# On ZeroGPU, spaces has to come before torch: it replaces CUDA outside decorated calls.
try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
from gradio import utils as gradio_utils
from gradio.utils import get_upload_folder
from gradio_client import utils as client_utils
from fastapi import Request
from fastapi.responses import HTMLResponse
from functools import wraps
import numpy as np
import uvicorn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import acemusic  # noqa: E402
import acemusic.compat  # noqa: E402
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
# GPUs without native bfloat16 (Colab T4): the INT4 Triton kernels need it, so use the
# plain bf16 checkpoint through the Transformers runtime, which runs it as float16.
if acemusic.compat.needs_half():
    if "ACEMUSIC_LM" not in os.environ:
        LM = "lm"
    if "ACEMUSIC_LM_BACKEND" not in os.environ:
        LM_BACKEND = "transformers"
if ON_SPACE:
    # TorchInductor fails under ZeroGPU's CUDA wrapper ("Handler already registered for
    # _cuda_exchangeDevice") and the decoder would fall back after a failed attempt.
    os.environ.setdefault("ACEMUSIC_COMPILE", "0")
# A Space visitor's song is capped so that one call fits the GPU time it asks for.
LONGEST = 240
DEFAULT_SECONDS = 60
# How long a cancelled song may take to stop: the language model checks at every token, the
# audio models between windows.
CANCEL_SECONDS = 30
RUN_LOCK = Lock()
ACTIVE_RUNS = set()
CANCELLED_RUNS = set()


def run_is_cancelled(run_id):
    with RUN_LOCK:
        return run_id in CANCELLED_RUNS


def model_folder() -> Path:
    """The model files, downloaded once: into persistent storage when the Space has it."""
    given = os.environ.get("ACEMUSIC_MODELS")
    if given:
        return Path(given)
    from huggingface_hub import snapshot_download

    root = Path("/data") if os.access("/data", os.W_OK) else HERE
    target = root / "models" / REPOSITORY.split("/")[-1]
    log.info("fetching {} ({}, dit, decoder) into {}", REPOSITORY, LM, target)
    try:
        snapshot_download(REPOSITORY, local_dir=target, allow_patterns=[f"{LM}/*", f"{LM}/**", "dit/**", "decoder/*"])
    except Exception as error:
        raise SystemExit(
            f"Could not download {REPOSITORY}: {error}\n"
            "If the repository is private or gated, set HF_TOKEN (Colab: add it to Secrets)."
        )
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

    env = Path(tempfile.gettempdir()) / "acemusic-sheetsage2-env2"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if (env / "ready").is_file():
        return python
    started = time.perf_counter()
    try:
        venv.EnvBuilder(with_pip=True, clear=True).create(env)
    except Exception:
        # Colab's Python often lacks ensurepip: make the environment without pip, then add pip.
        venv.EnvBuilder(with_pip=False, clear=True).create(env)
        import urllib.request

        getpip = Path(tempfile.gettempdir()) / "get-pip.py"
        urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", getpip)
        subprocess.run([str(python), str(getpip), "--quiet"], check=True)
    purelib = subprocess.run(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    # Colab keeps torch in dist-packages, so both names count.
    parents = [
        path
        for path in dict.fromkeys(sys.path)
        if path.endswith(("site-packages", "dist-packages")) and Path(path).is_dir() and not path.startswith(str(env))
    ]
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
# SheetSage2 (covers only) is fetched and set up on the first cover, not at start-up, so a
# failed download or environment cannot keep the rest of the app from running (Colab).
_SHEETSAGE2_CACHE = {}


def sheetsage2_ready():
    """(python, root) of SheetSage2, prepared on first use."""
    if not _SHEETSAGE2_CACHE:
        try:
            root = sheetsage2_folder()
            python = sheetsage2_python()
        except Exception as error:
            log.error("SheetSage2 setup failed: {}", error)
            raise gr.Error(f"Cover mode is unavailable: SheetSage2 could not be set up ({error}).")
        _SHEETSAGE2_CACHE.update(python=python, root=root)
    return _SHEETSAGE2_CACHE["python"], _SHEETSAGE2_CACHE["root"]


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

    sheetsage2_python_path, sheetsage2_root = sheetsage2_ready()
    with tempfile.TemporaryDirectory(prefix="sheetsage2-") as out:
        result_file = Path(out) / "result.json"
        done = subprocess.run(
            [
                str(sheetsage2_python_path),
                str(RUNNER),
                "--root",
                str(sheetsage2_root),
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
    return spaces.GPU(size="xlarge", duration=gpu_seconds)(function)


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
    upload_folder = Path(get_upload_folder())
    upload_folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for kind in ("mp3", "flac"):
        fd, filename = tempfile.mkstemp(
            prefix=f"acemusic-{seed}-",
            suffix=f".{kind}",
            dir=upload_folder,
        )
        os.close(fd)
        path = Path(filename)
        try:
            write_audio(audio, path, kind)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        paths.append(str(path))
    return paths, f"Done: {len(audio) / SAMPLE_RATE:.0f} s, seed {seed}"


def _file_url(path: str) -> str:
    return f"/gradio_api/file={client_utils.encode_file_path(path)}"


def _as_media(path: str) -> dict:
    return {"path": path, "url": _file_url(path), "is_file": True}


def _uploaded_cover(value):
    """Normalize Gradio upload responses and allow only files inside its upload folder."""
    if not value:
        return None
    from urllib.parse import unquote

    requested = unquote(str(value))
    if "/gradio_api/file=" in requested:
        requested = requested.split("/gradio_api/file=", 1)[1]
    uploads = os.path.realpath(get_upload_folder())
    candidates = [requested]
    if not os.path.isabs(requested):
        candidates.insert(0, os.path.join(uploads, requested.lstrip("/")))
    elif not os.path.isfile(requested):
        candidates.append(os.path.join(uploads, os.path.basename(requested)))
    for candidate in candidates:
        resolved = os.path.realpath(candidate)
        if (
            os.path.commonpath([resolved, uploads]) == uploads
            and os.path.isfile(resolved)
        ):
            return resolved
    log.warning("Rejected a reference-audio path outside Gradio's upload folder")
    return None


def _finish_song(caption, lyrics="", seconds=DEFAULT_SECONDS, seed=-1, score=False, cover=None):
    """Consume the shared streaming generator, then master downloads outside the GPU call."""
    song = None
    for _chunk, _status, _plan, _abc, _file, next_song in compose(
        caption, lyrics, seconds, seed, score, cover or None
    ):
        if next_song:
            song = next_song
    if not song:
        raise gr.Error("The song ended without an audio master.")
    return master(song)


def ace_music_compose(caption: str, lyrics: str = "", seconds: float = DEFAULT_SECONDS,
                      seed: float = -1, score: bool = False) -> dict:
    """Generate a complete song for the Workflow canvas and return its MP3."""
    paths, _status = _finish_song(caption, lyrics, seconds, seed, score)
    return _as_media(paths[0])


def example(language):
    """A random description and lyrics from the examples, in a language or any."""
    pool = [item for item in EXAMPLES if language in ("any", item["language"])] or EXAMPLES
    item = random.choice(pool)
    return item["caption"], item["lyrics"]


LANGUAGES = ["any", *sorted({item["language"] for item in EXAMPLES})]

# The look of acemusic.ai: a black ground, #101010 panes with 30 px corners, black fields with
# a #2c2c2c line and 20 px corners, Unbounded at weight 300, outlined tag chips and one blue
# (#2950ff). Two panes, as acemusic.ai's Create page lays them out: the form (audio to cover,
# lyrics, style, advanced settings, Generate) and the song. Heights are fixed, not taken from
# the window: on a Space the page sits in an iframe that grows with its content.
CSS = """
.gradio-container {
  --ace-main:#2950ff; --ace-main-light:#94a8ff; --ace-pane:#101010; --ace-lite:#1d1d1d;
  --ace-bright:#2c2c2c; --ace-hover:#3a3a3a; --ace-muted:rgba(255,255,255,.5);
  --ace-grad:radial-gradient(ellipse 50% 170% at 50% 50%, #0040ff 0%, #0d5cfd 25%, #1979fb 50%, #32b3f8 100%);
}
gradio-app, .gradio-container { background:#000 !important }
.gradio-container { max-width:1280px !important; width:100% !important; margin:0 auto !important; padding:16px 20px 28px !important; font-weight:300 }
.gradio-container * { font-weight:300 }
.gradio-container footer { opacity:.5 }
.gradio-container.ace-embedded #ace-topbar, .gradio-container.ace-embedded footer { display:none !important }

#ace-topbar .html-container { padding:0 !important }
#ace-topbar .bar { display:flex; align-items:center; justify-content:space-between; gap:12px; margin:0 4px 6px }
#ace-topbar .brand { display:flex; align-items:center; gap:10px; min-width:0; overflow:hidden }
#ace-topbar .logo { font-size:18px; font-weight:700 !important; letter-spacing:-.01em; white-space:nowrap }
#ace-topbar .model { font-size:11px; color:var(--ace-main-light); border:1px solid rgba(148,168,255,.35); border-radius:12px; padding:3px 10px; white-space:nowrap }
#ace-topbar .tagline { color:var(--ace-muted); font-size:12px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
#ace-topbar a { flex:0 0 auto; text-decoration:none; color:#fff; background:var(--ace-lite); border-radius:20px; padding:9px 16px; font-size:12px; white-space:nowrap }
#ace-topbar a:hover { background:var(--ace-hover) }

.ace-pane { background:var(--ace-pane) !important; border:0 !important; border-radius:30px !important; padding:26px 20px 20px !important; gap:12px !important }
.ace-pane .form { background:transparent !important; border:0 !important; box-shadow:none !important; gap:12px !important }
.ace-pane-title h2 { font-size:16px !important; font-weight:400 !important; margin:0 0 2px 2px !important }

.ace-cbox { background:#000 !important; border:1px solid var(--ace-bright) !important; border-radius:20px !important; padding:14px 16px 12px !important; box-shadow:none !important }
.ace-cbox label > span, .ace-cbox [data-testid="block-info"], .ace-cbox .label-wrap span { font-size:12px !important; color:#fff !important; background:none !important; border:0 !important; padding:0 !important }
.ace-cbox textarea, .ace-cbox input { background:transparent !important; border:0 !important; box-shadow:none !important; padding:6px 0 0 !important; font-size:12px !important; line-height:1.65 !important; color:#fff !important }
.ace-cbox textarea::placeholder { color:rgba(255,255,255,.35) }
#ace-caption textarea { height:92px !important; overflow-y:auto !important }
#ace-lyrics textarea { height:236px !important; overflow-y:auto !important }
#ace-cover { padding:10px 12px !important }
#ace-cover .upload-container { padding-top:22px }
.ace-song .empty.large { min-height:88px !important; height:88px !important }
#ace-cover .upload-container .wrap, #ace-cover button.center { min-height:124px !important; height:124px !important }

#ace-chips { flex-wrap:wrap !important; gap:6px !important; align-items:center }
.ace-chip { flex:0 0 auto !important; min-width:0 !important; width:auto !important; height:30px !important; padding:0 12px !important; border-radius:15px !important; background:transparent !important; border:1px solid rgba(255,255,255,.14) !important; color:rgba(255,255,255,.72) !important; font-size:11px !important; box-shadow:none !important }
.ace-chip:hover { color:#fff !important; border-color:rgba(255,255,255,.4) !important }
#ace-surprise { color:#fff !important; background:var(--ace-lite) !important; border-color:transparent !important }
#ace-language { flex:0 0 auto !important; min-width:88px !important; max-width:110px }
#ace-language .wrap, #ace-language input { background:transparent !important; border-radius:15px !important; font-size:11px !important; min-height:30px !important; height:30px !important }

.ace-advanced { background:#000 !important; border:1px solid var(--ace-bright) !important; border-radius:20px !important; padding:4px 16px !important }
.ace-advanced > button, .ace-advanced .label-wrap { font-size:12px !important; color:#fff !important }
.ace-advanced .block { background:transparent !important; border:0 !important; box-shadow:none !important }
.ace-advanced input[type=number] { background:var(--ace-lite) !important; border:0 !important; border-radius:12px !important }

#ace-compose { width:100%; height:48px !important; min-height:48px !important; border:0 !important; border-radius:20px !important; background:var(--ace-main) !important; color:#fff !important; font-size:14px !important; box-shadow:none !important }
#ace-compose:hover { background:var(--ace-grad) !important }

.ace-song label > span, .ace-song [data-testid="block-info"] { font-size:12px !important; color:#fff !important; background:none !important; border:0 !important }
#ace-status, .ace-song #ace-status { background:transparent !important; border:0 !important; color:var(--ace-muted); font-variant-numeric:tabular-nums; min-height:20px; padding:0 4px !important; font-size:12px }
#ace-status .prose { font-size:12px; color:var(--ace-muted) }
#ace-plan textarea, #ace-plan input { background:transparent !important; border:0 !important; font-size:12px !important }
#ace-fine-print, .ace-song #ace-fine-print { background:transparent !important; border:0 !important; padding:0 4px !important }
#ace-fine-print .prose { font-size:11px; color:rgba(255,255,255,.35) }
#ace-fine-print a { color:rgba(255,255,255,.55) }

/* Landing-inspired Studio shell: spectral glow, glass panes and simple view tabs. */
gradio-app, .gradio-container { background:#050506 !important }
.gradio-container { max-width:1320px !important }
#ace-topbar .bar { min-height:58px; border-bottom:1px solid rgba(255,255,255,.09); padding:0 4px; margin-bottom:18px }
#ace-topbar .brand { background:none !important; padding:0 !important; border-radius:0 !important }
#ace-topbar .brand:hover { background:none !important }
#ace-topbar nav { display:flex; align-items:center; gap:6px; margin-left:auto; margin-right:18px }
#ace-topbar nav a { background:transparent !important; color:rgba(255,255,255,.55) !important; padding:8px 13px !important }
#ace-topbar nav a.active, #ace-topbar nav a:hover { color:#fff !important; background:rgba(255,255,255,.08) !important }
#ace-topbar .site-link { border:1px solid rgba(255,255,255,.12) }
.studio-intro { position:relative; overflow:hidden; text-align:center; padding:64px 24px 58px; margin:0 0 20px; border:1px solid rgba(255,255,255,.08); border-radius:30px; background:radial-gradient(ellipse 45% 115% at 50% 30%,rgba(39,72,255,.8),transparent 70%),radial-gradient(ellipse 45% 95% at 5% 90%,rgba(255,127,36,.65),transparent 72%),radial-gradient(ellipse 45% 95% at 95% 90%,rgba(255,127,36,.65),transparent 72%),#030306 }
.studio-intro:before { content:""; position:absolute; inset:-40% -10%; background:repeating-linear-gradient(105deg,transparent 0 18%,rgba(91,130,255,.13) 19% 20%,transparent 21% 34%); filter:blur(16px); transform:rotate(-4deg); pointer-events:none }
.studio-intro > * { position:relative }
.studio-intro > span { display:block; color:rgba(255,255,255,.7); font-size:10px; letter-spacing:.28em; margin-bottom:16px }
.studio-intro h1 { max-width:760px; margin:0 auto 14px; font-size:38px; line-height:1.12; letter-spacing:-.045em; font-weight:500 !important }
.studio-intro p { color:rgba(255,255,255,.68); font-size:13px; margin:0 }
.ace-pane { background:rgba(15,15,20,.88) !important; border:1px solid rgba(255,255,255,.09) !important; backdrop-filter:blur(24px) }
.ace-cbox { background:rgba(0,0,0,.5) !important; border-color:rgba(255,255,255,.11) !important }
#ace-compose { background:linear-gradient(100deg,#2454ff,#3478ff) !important; box-shadow:0 8px 28px rgba(36,84,255,.28) !important }

/* Production workspace: neutral hardware surfaces, precise controls and arrangement lanes. */
:root { color-scheme:dark }
gradio-app, .gradio-container { background:#08090b !important }
.gradio-container { max-width:1460px !important; padding:12px 22px 30px !important; color:#d9dee8 }
#ace-topbar .bar { min-height:54px; margin:0; padding:0 2px; border-bottom:1px solid #22262d }
#ace-topbar .logo { font-size:16px; letter-spacing:-.035em }
#ace-topbar .model { border-radius:5px; padding:2px 7px; font-size:9px; text-transform:uppercase }
#ace-topbar nav a { border-radius:5px !important; font-size:11px !important }
#ace-topbar .site-link { border-radius:6px; font-size:10px !important; padding:7px 11px !important }
.session-strip { min-height:68px; display:flex; align-items:center; gap:24px; margin:14px 0 16px; padding:12px 16px; background:#101216; border:1px solid #252a32; border-radius:10px; box-shadow:0 10px 35px rgba(0,0,0,.22) }
.session-name { display:flex; align-items:center; gap:11px; min-width:250px }
.session-icon { width:32px; height:32px; display:grid; place-items:center; color:#7da2ff; background:#192238; border:1px solid #2c3e69; border-radius:7px; font-size:12px }
.session-name strong { display:block; color:#edf1f7; font-size:12px; font-weight:550 !important; letter-spacing:-.01em }
.session-name small { display:block; margin-top:4px; color:#687386; font-size:8px; letter-spacing:.15em }
.session-format { display:flex; align-items:center; gap:0; margin-left:auto }
.session-format span { padding:0 15px; border-right:1px solid #2b3038; color:#8d98aa; font-size:10px; font-variant-numeric:tabular-nums }
.session-format span:last-child { border-right:0 }
.session-state { display:flex; align-items:center; gap:7px; padding:7px 10px; color:#79bfa7; background:#111c19; border:1px solid #203a31; border-radius:5px; font-size:8px; letter-spacing:.1em; white-space:nowrap }
.session-state i { width:5px; height:5px; border-radius:50%; background:#62d0a5; box-shadow:0 0 8px rgba(98,208,165,.65) }
.ace-pane { background:#101216 !important; border:1px solid #252a32 !important; border-radius:11px !important; padding:18px !important; box-shadow:0 12px 34px rgba(0,0,0,.2) !important; backdrop-filter:none !important }
.ace-inspector { align-self:start }
.ace-workspace { background:#0e1013 !important }
.panel-heading, .workspace-head { margin:0 1px 9px; padding:0 0 13px; border-bottom:1px solid #252a32 }
.panel-heading > span, .workspace-head > div > span { display:block; color:#647187; font-size:8px; letter-spacing:.18em; margin-bottom:5px }
.panel-heading h2, .workspace-head h2 { margin:0; color:#e8ecf4; font-size:14px; line-height:1.2; font-weight:550 !important; letter-spacing:-.02em }
.workspace-head { display:flex; justify-content:space-between; align-items:center }
.workspace-badge { color:#8293b1; background:#151a23; border:1px solid #293244; border-radius:4px; padding:6px 8px; font-size:8px; letter-spacing:.1em; white-space:nowrap }
.ace-cbox { background:#0b0d10 !important; border:1px solid #272c34 !important; border-radius:7px !important; padding:12px 13px 10px !important }
.ace-cbox label > span, .ace-cbox [data-testid="block-info"], .ace-cbox .label-wrap span, .ace-song label > span, .ace-song [data-testid="block-info"] { color:#929cad !important; font-size:9px !important; font-weight:500 !important; letter-spacing:.055em; text-transform:uppercase }
.ace-cbox textarea, .ace-cbox input { color:#d8dee8 !important; font-size:11px !important; line-height:1.65 !important }
#ace-caption textarea { height:86px !important }
#ace-lyrics textarea { height:210px !important }
#ace-cover .upload-container .wrap, #ace-cover button.center { min-height:96px !important; height:96px !important }
#ace-cover .upload-container { padding-top:12px }
#ace-chips { gap:5px !important; padding:1px 0 3px }
.ace-chip { height:26px !important; padding:0 8px !important; border-radius:4px !important; border-color:#2b313a !important; background:#14171c !important; color:#8f99a9 !important; font-size:9px !important }
.ace-chip:hover { color:#e4e9f2 !important; border-color:#465165 !important; background:#1a1f27 !important }
#ace-surprise { color:#aebfe7 !important; background:#171e2b !important; border-color:#293b5c !important }
#ace-language { min-width:76px !important; max-width:92px }
#ace-language .wrap, #ace-language input { border-radius:4px !important; height:26px !important; min-height:26px !important; font-size:9px !important }
.ace-advanced { background:#0c0e11 !important; border:1px solid #272c34 !important; border-radius:7px !important; padding:4px 12px !important }
.ace-advanced > button, .ace-advanced .label-wrap { color:#9ca6b7 !important; font-size:10px !important }
.ace-advanced input[type=number] { background:#14171c !important; border:1px solid #2a3039 !important; border-radius:5px !important }
#ace-compose { height:42px !important; min-height:42px !important; border-radius:6px !important; background:#315fda !important; color:#fff !important; font-size:11px !important; font-weight:550 !important; letter-spacing:.02em; box-shadow:0 7px 20px rgba(34,79,194,.2) !important }
#ace-compose:hover { background:#3d6cec !important }
.timeline-ruler { height:31px; display:grid; grid-template-columns:repeat(6,1fr); align-items:end; padding:0 8px 6px; color:#566174; background:repeating-linear-gradient(90deg,#282e37 0 1px,transparent 1px calc(100% / 24)); border:1px solid #242a32; border-bottom:0; border-radius:5px 5px 0 0; font-size:8px; font-variant-numeric:tabular-nums }
.timeline-ruler span:last-child { text-align:right }
.timeline-ruler span:not(:first-child):not(:last-child) { text-align:center }
.track-heading { min-height:39px; display:flex; align-items:center; justify-content:space-between; gap:12px; padding:0 11px; background:#12161c; border:1px solid #242a32; border-radius:0 0 5px 5px; margin-bottom:10px }
.track-heading > div { display:flex; align-items:center; gap:8px }
.track-heading i { width:4px; height:18px; background:#557fe9; border-radius:2px }
.track-heading strong { color:#b9c4d5; font-size:10px; font-weight:500 !important }
.track-heading > span { color:#5f6c80; font-size:8px; letter-spacing:.05em }
#ace-status, .ace-song #ace-status { min-height:18px; padding:0 2px !important; color:#738097 }
#ace-status .prose { color:#738097; font-size:10px; font-variant-numeric:tabular-nums }
#ace-player { background:#0a0c0f !important; border-color:#29313d !important }
#ace-player audio { width:100%; height:38px; filter:invert(1) hue-rotate(180deg) brightness(.72) contrast(1.35); opacity:.9 }
#ace-plan textarea, #ace-plan input { color:#9fb9db !important; font-family:"SFMono-Regular",Consolas,"Liberation Mono",monospace !important; font-size:10px !important; letter-spacing:.01em }
#ace-exports { border-color:#29313d !important }
#ace-exports .file-preview, #ace-exports table { font-size:10px !important }
.ace-workspace .ace-advanced { margin-top:2px }
.ace-workspace .ace-advanced code, .ace-workspace .ace-advanced textarea { font-size:10px !important }
#ace-fine-print .prose { color:#525e70; font-size:9px; line-height:1.55 }
#ace-fine-print a { color:#7486a6 }

/* Advanced production workspace: track navigation, monitoring and tabbed inspection. */
#ace-studio-grid { gap:12px !important; align-items:stretch !important }
#ace-studio-grid > .ace-pane { min-width:0 }
.ace-tracklist { padding:12px 10px !important; background:#0d0f12 !important; align-self:stretch }
.track-panel-heading { height:34px; display:flex; align-items:center; justify-content:space-between; padding:0 5px 10px; border-bottom:1px solid #242a32; color:#778398; font-size:8px; letter-spacing:.16em }
.track-panel-heading b { min-width:20px; padding:3px 5px; text-align:center; color:#657187; background:#15191f; border:1px solid #272e38; border-radius:4px; font-size:8px; font-weight:500 }
.track-row { position:relative; display:flex; align-items:center; gap:8px; min-height:57px; margin-top:6px; padding:8px 7px; border:1px solid transparent; border-radius:6px }
.track-row.active { background:#151a24; border-color:#29364f }
.track-row.active:before { content:""; position:absolute; left:-1px; top:9px; bottom:9px; width:2px; background:#6d91ee; border-radius:2px }
.track-color { flex:0 0 auto; width:3px; height:27px; border-radius:2px }
.track-color.song { background:#6c8fe8 }.track-color.reference { background:#b28a5c }.track-color.notation { background:#5a9c91 }
.track-row > div { min-width:0; flex:1 }
.track-row strong { display:block; overflow:hidden; color:#aeb8c9; font-size:9px; font-weight:500 !important; text-overflow:ellipsis; white-space:nowrap }
.track-row.active strong { color:#d5e0f5 }
.track-row small { display:block; margin-top:5px; color:#505d71; font-size:6px; letter-spacing:.09em; white-space:nowrap }
.track-row > b { color:#4d596c; font-family:"SFMono-Regular",Consolas,monospace; font-size:7px; font-weight:400 }
.routing-panel { margin:22px 4px 0; padding:13px 9px; border-top:1px solid #242a32; border-bottom:1px solid #242a32; text-align:center }
.routing-panel > span { display:block; margin-bottom:12px; text-align:left; color:#5b687b; font-size:7px; letter-spacing:.15em }
.routing-panel > div { padding:7px 4px; color:#8692a5; background:#12161b; border:1px solid #242b34; border-radius:4px; font-size:7px }
.routing-panel > i { display:block; height:16px; color:#3f4b5f; font-size:9px; font-style:normal; line-height:16px }
.routing-panel > .master-node { color:#9cb4e7; background:#141c2b; border-color:#283c61 }
.tracklist-footer { margin:18px 5px 0 }
.tracklist-footer > span { display:block; color:#526075; font-size:7px; letter-spacing:.14em }
.tracklist-footer strong { display:block; margin-top:7px; color:#929fb4; font-size:9px; font-weight:500 !important }
.tracklist-footer small { display:block; margin-top:5px; color:#4f5c6e; font-size:7px }
.transport-deck { height:58px; display:flex; align-items:center; gap:13px; margin-bottom:10px; padding:8px 12px; background:#0a0c0f; border:1px solid #282f39; border-radius:6px }
#ace-transport-toggle { flex:0 0 auto; width:34px; height:34px; padding:0 0 2px; color:#dce7ff; background:#1c2943; border:1px solid #354d7c; border-radius:50%; font-size:13px; line-height:1; box-shadow:inset 0 1px 0 rgba(255,255,255,.05) }
#ace-transport-toggle:hover { background:#263b64; border-color:#5275b7 }
#ace-transport-toggle.playing { color:#a9c9ff; background:#243758 }
.transport-time { min-width:137px }
.transport-time > span { display:block; color:#c5d4ef; font-family:"SFMono-Regular",Consolas,"Liberation Mono",monospace; font-size:15px; font-variant-numeric:tabular-nums; letter-spacing:.02em }
.transport-time small { display:block; margin-top:3px; color:#4d5a70; font-size:6px; letter-spacing:.14em }
.monitor-label { display:flex; align-items:center; gap:7px; margin-left:auto; color:#5f6f86; font-size:7px; letter-spacing:.12em; white-space:nowrap }
.monitor-label i { width:5px; height:5px; border-radius:50%; background:#6595ec; box-shadow:0 0 8px rgba(101,149,236,.6) }
.waveform-shell { position:relative; height:210px; overflow:hidden; background:#090b0e; border:1px solid #29313c; border-bottom:0; border-radius:5px 5px 0 0 }
#ace-waveform { display:block; width:100%; height:100%; cursor:crosshair; touch-action:none }
.waveform-label { position:absolute; top:9px; left:10px; color:#445168; font-size:6px; letter-spacing:.13em; pointer-events:none }
.waveform-shell + .track-heading { border-radius:0 0 5px 5px }
.session-state.busy { color:#c6a66d; background:#1d1911; border-color:#3b3120 }
.session-state.busy i { background:#e6b55f; box-shadow:0 0 8px rgba(230,181,95,.6); animation:aceEnginePulse 1.15s infinite }
@keyframes aceEnginePulse { 50% { opacity:.35 } }
.ace-inspector .tab-nav { margin-bottom:12px; padding:3px; gap:3px; background:#0b0d10; border:1px solid #252b34; border-radius:6px }
.ace-inspector .tab-nav button { min-height:29px; padding:0 10px; color:#748095; background:transparent; border:0; border-radius:4px; font-size:9px; font-weight:500 }
.ace-inspector .tab-nav button.selected { color:#d7e1f2; background:#1a202a; box-shadow:inset 0 0 0 1px #2c3543 }
.ace-inspector .tabitem { padding:0; border:0; background:transparent }
.ace-inspector #ace-lyrics textarea { height:178px !important }
.inspector-hint { margin:9px 0 3px; padding:12px; background:#0c0f13; border:1px solid #252c35; border-radius:6px }
.inspector-hint strong { display:block; margin-bottom:7px; color:#7789a6; font-size:7px; letter-spacing:.12em; font-weight:500 !important }
.inspector-hint span { display:block; color:#5d6a7d; font-size:9px; line-height:1.65 }
.ace-inspector #ace-compose { margin-top:11px }
.ace-inspector #ace-fine-print { margin-top:4px }
#ace-player { padding:8px 10px !important }
#ace-player label > span { font-size:7px !important }
#ace-player audio { height:32px }
.ace-workspace #ace-plan { margin-top:4px }

/* Refined monitoring mixer and mastering export presentation. */
.monitor-volume { display:flex; align-items:center; gap:7px; min-width:104px }
#ace-mute { width:31px; height:23px; padding:0; color:#7e91b4; background:#111720; border:1px solid #28354a; border-radius:4px; font-size:6px; letter-spacing:.04em }
#ace-mute:hover { color:#c0d2f3; border-color:#405b8a }
#ace-mute.muted { width:42px; color:#d3a77a; background:#1e1711; border-color:#473421 }
#ace-volume { --volume-level:90%; width:68px; height:3px; margin:0; appearance:none; -webkit-appearance:none; background:linear-gradient(90deg,#668ee8 0 var(--volume-level),#273041 var(--volume-level) 100%); border-radius:3px; outline:none }
#ace-volume::-webkit-slider-thumb { width:9px; height:9px; appearance:none; -webkit-appearance:none; background:#b9cdf6; border:2px solid #273a5d; border-radius:50%; cursor:pointer }
#ace-volume::-moz-range-thumb { width:7px; height:7px; background:#b9cdf6; border:2px solid #273a5d; border-radius:50%; cursor:pointer }
.native-audio { margin-top:8px !important; background:#0b0e12 !important; border-color:#242c37 !important }
.native-audio > button { color:#66758d !important; font-size:8px !important; letter-spacing:.05em }
.native-audio #ace-player { padding:5px 0 0 !important; background:transparent !important; border:0 !important; box-shadow:none !important }
.native-audio #ace-player .label-wrap, .native-audio #ace-player > label { display:none !important }
.exports-heading { display:flex; align-items:flex-end; justify-content:space-between; gap:14px; margin:15px 0 8px; padding:0 2px }
.exports-heading > div:first-child > span { display:block; margin-bottom:4px; color:#59677e; font-size:7px; letter-spacing:.15em }
.exports-heading strong { color:#cbd5e5; font-size:11px; font-weight:500 !important }
.export-formats { display:flex; gap:5px }
.export-formats span { padding:4px 6px; color:#72829d; background:#111720; border:1px solid #263145; border-radius:4px; font-size:6px; letter-spacing:.06em; white-space:nowrap }
#ace-exports { min-height:0 !important; padding:0 !important; background:transparent !important; border:0 !important; box-shadow:none !important }
#ace-exports > .label-wrap, #ace-exports > label { display:none !important }
#ace-exports .wrap, #ace-exports .file-preview { padding:0 !important; background:transparent !important; border:0 !important; box-shadow:none !important }
#ace-exports .file-preview table { width:100%; border-spacing:0 6px !important; background:transparent !important }
#ace-exports .file-preview thead { display:none }
#ace-exports .file-preview tr { background:#10151c !important }
#ace-exports .file-preview td { padding:11px 12px !important; color:#aebdd4 !important; background:#10151c !important; border-top:1px solid #26303d !important; border-bottom:1px solid #26303d !important; font-size:10px !important }
#ace-exports .file-preview td:first-child { border-left:1px solid #26303d !important; border-radius:6px 0 0 6px }
#ace-exports .file-preview td:last-child { border-right:1px solid #26303d !important; border-radius:0 6px 6px 0 }
#ace-exports .file-preview a { color:#b8cdf2 !important; text-decoration:none !important }
#ace-exports .file-preview a:hover { color:#e0eaff !important }
#ace-exports .file-preview button { color:#71829e !important; background:transparent !important }

/* Creation + library + details application shell. */
gradio-app, .gradio-container { background:#08090b !important }
.gradio-container { max-width:1600px !important; padding:12px 14px 102px !important }
#ace-studio-grid { gap:10px !important; align-items:flex-start !important }
#ace-studio-grid > .ace-pane { min-width:0 }
.ace-navrail { order:0 }.ace-createpanel { order:1 }.ace-library { order:2 }.ace-detailpanel { order:3 }
.ace-pane { background:#0e0f12 !important; border:1px solid #20242b !important; border-radius:12px !important; box-shadow:0 10px 28px rgba(0,0,0,.18) !important }
.ace-navrail { position:sticky; top:12px; min-height:calc(100vh - 126px); padding:12px 7px !important; background:#0c0d10 !important }
.rail-brand { height:48px; display:flex; align-items:center; justify-content:center; gap:5px; color:#eef1f7; border-bottom:1px solid #22262d; margin-bottom:13px }
.rail-brand span { color:#9db5f3; font-size:16px; font-weight:750; letter-spacing:-.09em }
.rail-brand b { font-size:10px; letter-spacing:.04em }
.rail-nav { display:flex; flex-direction:column; gap:6px }
.rail-nav a, .rail-section a { min-height:48px; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:5px; color:#657083; border:1px solid transparent; border-radius:8px }
.rail-nav a:hover, .rail-section a:hover { color:#c4cfdf; background:#14171c }
.rail-nav a.active { color:#e3e9f4; background:#181b21; border-color:#282d36 }
.rail-nav i, .rail-section i { height:16px; color:inherit; font-size:14px; font-style:normal; line-height:16px }
.rail-nav span, .rail-section a span { font-size:7px }
.rail-section { margin-top:24px; padding-top:16px; border-top:1px solid #22262d }
.rail-section > span { display:block; margin:0 0 8px; color:#3e4858; font-size:6px; letter-spacing:.1em; text-align:center }
.rail-bottom { position:absolute; left:7px; right:7px; bottom:13px; padding:10px 4px; text-align:center; border-top:1px solid #22262d }
.rail-bottom i { display:block; width:6px; height:6px; margin:0 auto 7px; background:#65b99c; border-radius:50%; box-shadow:0 0 8px rgba(101,185,156,.4) }
.rail-bottom span { display:block; color:#8792a4; font-size:7px }.rail-bottom small { display:block; margin-top:4px; color:#465163; font-size:6px }
.ace-createpanel, .ace-library, .ace-detailpanel { min-height:720px }
.create-heading, .library-heading { min-height:49px; display:flex; align-items:flex-start; justify-content:space-between; gap:10px; padding:2px 1px 12px; border-bottom:1px solid #22262d; margin-bottom:12px }
.create-heading > div > span, .library-heading > div > span { display:block; margin-bottom:4px; color:#525e70; font-size:7px; letter-spacing:.14em }
.create-heading h2, .library-heading h2 { margin:0; color:#e4e9f1; font-size:16px; font-weight:550 !important; letter-spacing:-.025em }
.create-heading > b { padding:5px 7px; color:#8995a8; background:#14171c; border:1px solid #282d35; border-radius:5px; font-size:7px; font-weight:450; white-space:nowrap }
.ace-createpanel .tab-nav { margin-bottom:10px }
.ace-createpanel .ace-cbox { background:#0a0b0e !important; border-color:#252a32 !important }
.ace-createpanel #ace-lyrics textarea { height:236px !important }
.ace-createpanel #ace-compose { position:sticky; bottom:82px; margin-top:12px; background:#2f5edb !important; border-radius:7px !important }
.ace-createpanel #ace-fine-print { margin-top:10px }
.library-heading-actions { display:flex; align-items:center; gap:7px }
.library-heading-actions > b { color:#566276; font-size:7px; font-weight:450; white-space:nowrap }
#ace-open-reference { height:28px; padding:0 9px; color:#a6b5cf; background:#151a22; border:1px solid #2a3547; border-radius:6px; font-size:8px; white-space:nowrap }
#ace-open-reference:hover { color:#e0e9fa; background:#1b2432 }
.library-toolbar { display:flex; align-items:center; gap:10px; margin-bottom:12px }
.library-toolbar > label { flex:1; height:34px; display:flex; align-items:center; gap:8px; padding:0 10px; background:#0a0b0e; border:1px solid #242932; border-radius:7px }
.library-toolbar > label > span { color:#5d6879; font-size:14px }
#ace-library-search { width:100%; border:0; outline:0; background:transparent; color:#cbd4e2; font-size:10px }
#ace-library-search::placeholder { color:#4b5667 }
.library-toolbar > span { color:#465265; font-size:6px; letter-spacing:.12em; white-space:nowrap }
.session-list { max-height:250px; display:flex; flex-direction:column; gap:7px; overflow:auto; padding-right:2px }
.library-track { display:flex; align-items:center; gap:11px; min-height:72px; padding:9px; background:#111318; border:1px solid #232831; border-radius:9px; cursor:pointer; transition:background .15s,border-color .15s }
.library-track:hover { background:#151920; border-color:#333c4a }
.library-track.selected { background:#151a24; border-color:#344563 }
.library-art { --art-hue:230; flex:0 0 auto; width:51px; height:51px; display:grid; place-items:center; color:rgba(255,255,255,.75); background:linear-gradient(135deg,hsl(var(--art-hue) 62% 45%),#131724 68%,#07080b); border:1px solid rgba(255,255,255,.12); border-radius:7px; font-size:11px; font-weight:650; text-shadow:0 1px 8px rgba(0,0,0,.4) }
.library-track-body { flex:1; min-width:0 }
.library-track-body strong { display:block; overflow:hidden; color:#cbd4e2; font-size:11px; font-weight:500 !important; text-overflow:ellipsis; white-space:nowrap }
.library-track-body > span { display:-webkit-box; overflow:hidden; margin-top:5px; color:#657185; font-size:8px; line-height:1.45; -webkit-box-orient:vertical; -webkit-line-clamp:2 }
.library-track-body small { display:block; margin-top:5px; color:#4e5b6e; font-size:7px }
.library-actions { display:flex; gap:4px }
.library-actions a { padding:5px 6px; color:#7385a4; background:#121821; border:1px solid #27344a; border-radius:4px; font-size:6px }
.library-actions a:hover { color:#c3d6f8; border-color:#3c547f }
.library-empty { padding:28px 16px; color:#4f5b6d; background:#0b0d10; border:1px dashed #272d37; border-radius:8px; font-size:9px; line-height:1.6; text-align:center }
.library-empty[hidden] { display:none }
.selected-monitor { margin-top:18px; overflow:hidden; background:#0a0c0f; border:1px solid #252c36; border-radius:9px }
.selected-monitor-head { min-height:53px; display:flex; align-items:center; justify-content:space-between; gap:10px; padding:10px 12px }
.selected-monitor-head > div:first-child > span { display:block; margin-bottom:5px; color:#526077; font-size:6px; letter-spacing:.13em }
.selected-monitor-head strong { display:block; max-width:310px; overflow:hidden; color:#b9c8df; font-size:10px; font-weight:500 !important; text-overflow:ellipsis; white-space:nowrap }
.selected-monitor .session-state { font-size:6px; padding:6px 8px }
.selected-monitor .timeline-ruler { border-left:0; border-right:0 }
.selected-monitor .waveform-shell { height:165px; border-left:0; border-right:0; border-radius:0 }
.ace-library #ace-status { padding:8px 3px 0 !important }
.detail-topline { display:flex; align-items:center; justify-content:space-between; margin-bottom:12px; color:#566174; font-size:7px; letter-spacing:.11em }
.detail-topline b { color:#52627d; font-size:6px; font-weight:450 }
.detail-artwork { --art-hue:230; position:relative; height:174px; display:grid; place-items:center; overflow:hidden; color:rgba(255,255,255,.64); background:radial-gradient(circle at 30% 20%,hsl(var(--art-hue) 70% 55%),transparent 48%),linear-gradient(145deg,hsl(var(--art-hue) 48% 30%),#111522 58%,#08090c); border:1px solid #2a303c; border-radius:10px; font-size:35px; font-weight:700; letter-spacing:-.06em; text-shadow:0 4px 25px rgba(0,0,0,.35) }
.detail-artwork:before { content:""; position:absolute; inset:0; background:repeating-linear-gradient(115deg,transparent 0 15px,rgba(255,255,255,.035) 16px 17px); mix-blend-mode:screen }
.detail-artwork:after { content:"ACE MUSIC · GENERATED MASTER"; position:absolute; left:11px; bottom:9px; color:rgba(255,255,255,.38); font-size:6px; letter-spacing:.13em; font-weight:450 }
.detail-title { padding:14px 2px 11px }
.detail-title > span { color:#536076; font-size:6px; letter-spacing:.14em }
.detail-title h2 { overflow:hidden; margin:6px 0 5px; color:#e0e6f0; font-size:16px; line-height:1.25; font-weight:550 !important; letter-spacing:-.03em; text-overflow:ellipsis; white-space:nowrap }
.detail-title p { margin:0; color:#637086; font-size:8px }
.use-create { width:100%; height:31px; margin-bottom:11px; color:#9daecb; background:#151a22; border:1px solid #293445; border-radius:6px; font-size:9px }
.use-create:hover:not(:disabled) { color:#dce8fb; background:#1b2431; border-color:#3a4d6d }
.use-create:disabled { opacity:.4; cursor:default }
.ace-detailpanel #ace-plan { margin-bottom:12px }
.detail-copy { margin:0 1px 13px; padding-top:11px; border-top:1px solid #232830 }
.detail-copy > span { color:#59667b; font-size:7px; letter-spacing:.12em }
.detail-copy p { max-height:62px; overflow:auto; margin:7px 0 0; color:#8a96a9; font-size:9px; line-height:1.6; white-space:pre-wrap }
.lyrics-copy p { max-height:120px; color:#788699 }
.ace-detailpanel .exports-heading { align-items:flex-start; flex-direction:column; gap:7px }
.ace-detailpanel .export-formats { width:100% }
.ace-detailpanel #ace-exports .file-preview td { padding:9px 8px !important; font-size:8px !important }
.bottom-player { position:fixed; z-index:1000; left:0; right:0; bottom:0; height:76px; display:grid; grid-template-columns:1fr auto 1fr; align-items:center; gap:20px; padding:10px 22px; background:rgba(12,14,17,.96); border-top:1px solid #292e37; box-shadow:0 -12px 35px rgba(0,0,0,.3); backdrop-filter:blur(18px) }
.bottom-track { display:flex; align-items:center; gap:11px; min-width:0 }
.bottom-art { --art-hue:230; flex:0 0 auto; width:45px; height:45px; display:grid; place-items:center; color:rgba(255,255,255,.7); background:linear-gradient(135deg,hsl(var(--art-hue) 62% 45%),#121625 70%); border:1px solid #303847; border-radius:7px; font-size:10px; font-weight:650 }
.bottom-track > div:last-child { min-width:0 }
.bottom-track strong { display:block; max-width:300px; overflow:hidden; color:#d4dce9; font-size:11px; font-weight:500 !important; text-overflow:ellipsis; white-space:nowrap }
.bottom-track small { display:block; margin-top:5px; color:#59677c; font-size:6px; letter-spacing:.1em }
.bottom-transport { display:flex; align-items:center; gap:13px }
.bottom-transport #ace-transport-toggle { width:36px; height:36px; font-size:13px }
#ace-timecode { color:#aebeda; font-family:"SFMono-Regular",Consolas,monospace; font-size:12px; font-variant-numeric:tabular-nums }
.bottom-tools { display:flex; align-items:center; justify-content:flex-end; gap:17px }
.player-download { padding:7px 9px; color:#91a8d3; background:#151d2b; border:1px solid #293c60; border-radius:5px; font-size:7px }
.player-download:hover { color:#d6e5ff; background:#1b2940 }
.player-download.disabled { opacity:.35; pointer-events:none }
.bottom-tools .monitor-volume { min-width:112px }

@media (max-width: 1100px) {
  .ace-navrail { display:none !important }
}

@media (max-width: 900px) {
  .ace-tracklist { display:none !important }
  .waveform-shell { height:180px }
}

@media (max-width: 760px) {
  .gradio-container { padding:8px !important }
  #ace-topbar .tagline, #ace-topbar .model, #ace-topbar .long, #ace-topbar .site-link { display:none }
  #ace-topbar nav { margin-right:0; gap:0 }
  #ace-topbar nav a { padding:7px 9px !important }
  #ace-topbar .logo { font-size:15px }
  #ace-topbar a { padding:7px 10px; font-size:10px }
  .session-strip { gap:10px; padding:10px; min-height:58px }
  .session-name { min-width:0 }
  .session-name small, .session-format, .workspace-badge { display:none }
  .session-state { margin-left:auto; font-size:7px; padding:6px }
  .ace-pane { border-radius:9px !important; padding:13px !important }
  .timeline-ruler span:nth-child(2), .timeline-ruler span:nth-child(4) { visibility:hidden }
  .track-heading > span, .monitor-label { display:none }
  .transport-deck { gap:10px; padding:8px 10px }
  .transport-time > span { font-size:13px }
  .waveform-shell { height:155px }
  .ace-inspector .tab-nav button { padding:0 8px; font-size:8px }
  .monitor-volume { margin-left:auto; min-width:91px }
  #ace-volume { width:54px }
  .export-formats span { font-size:5px; padding:4px }
  .ace-createpanel, .ace-library, .ace-detailpanel { min-height:0 }
  .ace-createpanel #ace-lyrics textarea { height:190px !important }
  .library-toolbar > span, .library-heading-actions > b { display:none }
  .library-track { gap:8px; padding:8px }
  .library-art { width:43px; height:43px }
  .library-actions { flex-direction:column }
  .detail-artwork { height:210px }
  .bottom-player { height:68px; grid-template-columns:1fr auto; gap:8px; padding:8px 11px }
  .bottom-track small, .player-download { display:none }
  .bottom-track strong { max-width:125px; font-size:9px }
  .bottom-art { width:39px; height:39px }
  .bottom-transport { gap:7px }
  #ace-timecode { font-size:9px }
  .bottom-tools { display:none }
}
"""

# Unbounded comes from Google Fonts through HEAD. The theme names it as a plain font: Gradio's
# launch compares the theme with its built-in ones when analytics are on (as on a Space), and
# that comparison fails on a gr.themes.GoogleFont.
HEAD = (
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap">'
)
HEAD += "<script>\n" + (HERE / "studio_ui.js").read_text(encoding="utf-8") + "\n</script>"
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.neutral,
    radius_size=gr.themes.sizes.radius_lg,
    font=["Inter", "-apple-system", "PingFang SC", "Microsoft YaHei", "sans-serif"],
).set(
    body_background_fill="#000000",
    body_background_fill_dark="#000000",
    background_fill_primary="#101010",
    background_fill_primary_dark="#101010",
    background_fill_secondary="#000000",
    background_fill_secondary_dark="#000000",
    block_background_fill="#000000",
    block_background_fill_dark="#000000",
    block_border_color="#2c2c2c",
    block_border_color_dark="#2c2c2c",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_text_color="#ffffff",
    block_label_text_color_dark="#ffffff",
    block_title_text_color="#ffffff",
    block_title_text_color_dark="#ffffff",
    input_background_fill="#000000",
    input_background_fill_dark="#000000",
    border_color_primary="#2c2c2c",
    border_color_primary_dark="#2c2c2c",
    body_text_color="#ffffff",
    body_text_color_dark="#ffffff",
    body_text_color_subdued="rgba(255,255,255,.5)",
    body_text_color_subdued_dark="rgba(255,255,255,.5)",
    color_accent="#2950ff",
    color_accent_soft="#1d1d1d",
    color_accent_soft_dark="#1d1d1d",
    slider_color="#2950ff",
    slider_color_dark="#2950ff",
    checkbox_background_color_selected="#2950ff",
    checkbox_background_color_selected_dark="#2950ff",
    button_primary_background_fill="#2950ff",
    button_primary_background_fill_dark="#2950ff",
    button_primary_background_fill_hover="#4a70ff",
    button_primary_background_fill_hover_dark="#4a70ff",
    button_secondary_background_fill="#1d1d1d",
    button_secondary_background_fill_dark="#1d1d1d",
    button_secondary_background_fill_hover="#3a3a3a",
    button_secondary_background_fill_hover_dark="#3a3a3a",
    button_secondary_text_color="#ffffff",
    button_secondary_text_color_dark="#ffffff",
)

# The sites whose pages may embed this one without its header (with the link to acemusic.ai),
# Gradio's footer and the badge Hugging Face adds to a Space opened at its own address; their
# subdomains too. Anywhere else, embedded or not, the page shows all of them.
EMBED_HOSTS = [
    host.strip().lower()
    for host in os.environ.get("ACEMUSIC_EMBED_HOSTS", "acemusic.ai").split(",")
    if host.strip()
]

# Runs once the page has loaded. acemusic.ai is dark only, so the page is dark whatever the
# visitor's Hugging Face theme: the class goes on Gradio's own elements, never on <body>, so a
# page that embeds this one as a web component keeps its own.
#
# The page is "at home" when a page of EMBED_HOSTS embeds it: in a frame, the frame's parent
# (location.ancestorOrigins, which the parent cannot change; the referrer where a browser lacks
# it, which a parent can withhold but not forge); as a web component, the page it runs in. At
# home it leaves out its header and Gradio's footer, and in a frame also the Hugging Face badge,
# which sits outside Gradio's container in the frame's own document.
LOOK = """() => {
  if (window.aceStudioMount) window.aceStudioMount();
  const hosts = HOSTS;
  const allowed = (address) => {
    try {
      const host = new URL(address).hostname.toLowerCase();
      return hosts.some((name) => host === name || host.endsWith('.' + name));
    } catch (error) {
      return false;
    }
  };
  document.querySelectorAll('gradio-app, .gradio-container').forEach((element) => element.classList.add('dark'));
  const component = document.querySelector('gradio-app[src], gradio-app[space]') !== null;
  const framed = window.self !== window.top;
  let home = false;
  if (component) {
    home = allowed(window.location.href);
  } else if (framed) {
    const ancestors = window.location.ancestorOrigins;
    home = ancestors && ancestors.length ? allowed(ancestors[ancestors.length - 1]) && allowed(ancestors[0])
                                         : allowed(document.referrer);
  }
  if (!home) return;
  document.querySelectorAll('.gradio-container').forEach((element) => element.classList.add('ace-embedded'));
  if (framed && !component) {
    const style = document.createElement('style');
    style.textContent = '#huggingface-space-header { display: none !important; }';
    document.head.appendChild(style);
  }
}""".replace("HOSTS", json.dumps(EMBED_HOSTS))

# Style tags a visitor can add to the description, as acemusic.ai offers under its Style box.
TAGS = ["synth pop", "dream pop", "hip hop", "bossa nova", "rock", "ambient", "jazz", "female vocals"]


def add_tag(caption, tag):
    """The description with one more style tag, unless it already names it."""
    caption = (caption or "").strip()
    if tag.lower() in caption.lower():
        return caption
    return f"{caption}, {tag}" if caption else tag


first = example("en")


def landing_values(request: gr.Request):
    """Populate the streaming Studio from the custom landing page's query string."""
    params = request.query_params if request else {}
    from_landing = "caption" in params
    caption_value = params.get("caption", first[0])[:4000]
    lyrics_value = params.get("lyrics", "" if from_landing else first[1])[:12000]
    try:
        seconds_value = min(LONGEST, max(30, float(params.get("seconds", DEFAULT_SECONDS))))
    except (TypeError, ValueError):
        seconds_value = DEFAULT_SECONDS
    try:
        seed_value = int(params.get("seed", -1))
    except (TypeError, ValueError):
        seed_value = -1
    score_value = params.get("score", "").lower() in {"1", "true", "yes"}
    cover_value = _uploaded_cover(params.get("cover"))
    return caption_value, lyrics_value, cover_value, seconds_value, seed_value, score_value


with gr.Blocks(title="ACE Music V1 Flash — Studio", fill_width=True) as demo:
    with gr.Row(equal_height=False, elem_id="ace-studio-grid"):
        with gr.Column(scale=1, min_width=68, elem_classes=["ace-pane", "ace-navrail"]):
            gr.HTML(
                '<a class="rail-brand" href="https://acemusic.ai/" target="_blank" rel="noopener" title="acemusic.ai" aria-label="ACE Music on acemusic.ai"><span>ac</span><b>ACE</b></a>'
                '<nav class="rail-nav" aria-label="Studio navigation">'
                '<a href="/studio/" class="active"><i>＋</i><span>Create</span></a>'
                '<a href="/"><i>⌂</i><span>Home</span></a>'
                '<a href="/workflow/"><i>⌘</i><span>Workflow</span></a></nav>'
                '<div class="rail-section"><span>RESOURCES</span>'
                '<a href="https://huggingface.co/ACE-Music/ACE-Music-V1-Flash" target="_blank" rel="noopener"><i>◇</i><span>Model</span></a>'
                '<a href="/gradio_api/openapi.json" target="_blank" rel="noopener"><i>{ }</i><span>API</span></a></div>'
                '<div class="rail-bottom"><i></i><span>V1 Flash</span><small>48 kHz</small></div>'
            )
        with gr.Column(scale=6, min_width=350, elem_classes=["ace-pane", "ace-song", "ace-workspace", "ace-library"]):
            gr.HTML(
                '<div class="library-heading"><div><span>THIS BROWSER SESSION</span><h2>Session Library</h2></div>'
                '<div class="library-heading-actions"><b id="ace-library-count">0 TRACKS</b>'
                '<button id="ace-open-reference" type="button">⇧ Upload audio</button></div></div>'
                '<div class="library-toolbar"><label><span>⌕</span><input id="ace-library-search" type="search" '
                'placeholder="Search generated tracks…" aria-label="Search generated tracks"></label>'
                '<span>GENERATED MASTERS</span></div>'
                '<div id="ace-session-list" class="session-list"></div>'
                '<div id="ace-library-empty" class="library-empty">Generate a song to add it to this browser session.</div>'
                '<div class="selected-monitor"><div class="selected-monitor-head"><div><span>NOW MONITORING</span>'
                '<strong id="ace-library-selected">Untitled Session</strong></div>'
                '<div class="session-state" id="ace-engine-state"><i></i><span id="ace-engine-label">ENGINE READY</span></div></div>'
                '<div class="timeline-ruler"><span>00:00</span><span>00:30</span><span>01:00</span>'
                '<span>01:30</span><span>02:00</span><span>04:00</span></div>'
                '<div class="waveform-shell"><canvas id="ace-waveform" aria-label="Generated audio waveform"></canvas>'
                '<div class="waveform-label">WAVEFORM · CLICK TO SEEK</div></div></div>'
            )
            status = gr.Markdown(elem_id="ace-status")
        with gr.Column(scale=3, min_width=250, elem_classes=["ace-pane", "ace-detailpanel"]):
            gr.HTML(
                '<div class="detail-topline"><span>TRACK DETAILS</span><b>STEREO MASTER</b></div>'
                '<div id="ace-artwork" class="detail-artwork">AM</div>'
                '<div class="detail-title"><span>SELECTED TRACK</span><h2 id="ace-track-title">Untitled Session</h2>'
                '<p id="ace-track-subtitle">Draft · not yet generated</p></div>'
                '<button id="ace-use-in-create" class="use-create" type="button" disabled>＋ Use in Create</button>'
            )
            plan = gr.Textbox(label="Song Analysis · tempo, key and structure", interactive=False, elem_id="ace-plan", elem_classes="ace-cbox")
            gr.HTML(
                '<div class="detail-copy"><span>IDEA & STYLE</span><p id="ace-detail-idea">Describe your next song in the creation panel.</p></div>'
                '<div class="detail-copy lyrics-copy"><span>LYRICS</span><p id="ace-detail-lyrics">Instrumental · no lyrics supplied</p></div>'
                '<div class="exports-heading"><div><span>MASTERING</span><strong>Session Exports</strong></div>'
                '<div class="export-formats"><span>MP3 · 320 KBPS</span><span>FLAC · 24-BIT</span></div></div>'
            )
            file = gr.File(
                label="Master Exports",
                show_label=False,
                file_count="multiple",
                interactive=False,
                height=96,
                elem_id="ace-exports",
                elem_classes=["ace-cbox", "ace-export-files"],
            )
            with gr.Accordion("Score Editor · ABC notation", open=False, elem_classes="ace-advanced"):
                abc = gr.Code(show_label=False, language=None, interactive=False, lines=12, max_lines=12)
            with gr.Accordion("Native Audio Controls", open=False, elem_classes=["ace-advanced", "native-audio"]):
                player = gr.Audio(
                    label="Stereo Output",
                    show_label=False,
                    streaming=True,
                    autoplay=True,
                    interactive=False,
                    elem_id="ace-player",
                    elem_classes="ace-cbox",
                )
        with gr.Column(scale=3, min_width=250, elem_classes=["ace-pane", "ace-inspector", "ace-createpanel"]):
            gr.HTML('<div class="create-heading"><div><span>SONG SKETCH</span><h2>Create</h2></div><b>ACE Music v1 ⌄</b></div>')
            with gr.Tabs():
                with gr.Tab("Compose"):
                    caption = gr.Textbox(
                        label="Style Prompt",
                        value=first[0],
                        lines=4,
                        max_lines=4,
                        elem_id="ace-caption",
                        elem_classes="ace-cbox",
                        placeholder="Describe the genre, instruments, mood and vocal character…",
                    )
                    with gr.Row(elem_id="ace-chips"):
                        shuffle = gr.Button("Surprise me", size="sm", elem_id="ace-surprise", elem_classes="ace-chip")
                        language = gr.Dropdown(
                            LANGUAGES,
                            value="en",
                            label="Example language",
                            show_label=False,
                            container=False,
                            elem_id="ace-language",
                        )
                        tags = [gr.Button(tag, size="sm", elem_classes="ace-chip") for tag in TAGS]
                    lyrics = gr.Textbox(
                        label="Lyrics / Song Text",
                        value=first[1],
                        lines=10,
                        max_lines=12,
                        elem_id="ace-lyrics",
                        elem_classes="ace-cbox",
                        placeholder="Write lyrics here, or leave empty for an instrumental",
                    )
                with gr.Tab("Reference"):
                    cover = gr.Audio(
                        label="Reference Audio · melody and chords (optional)",
                        sources=["upload"],
                        type="filepath",
                        elem_id="ace-cover",
                        elem_classes="ace-cbox",
                    )
                    gr.HTML('<div class="inspector-hint"><strong>REFERENCE ARRANGEMENT</strong><span>Upload a song to preserve its melody and chords. Its duration sets the cover length, up to 240 seconds.</span></div>')
                with gr.Tab("Session"):
                    seconds = gr.Slider(30, LONGEST, value=DEFAULT_SECONDS, step=10, label="Arrangement Length (seconds)", elem_id="ace-duration")
                    seed = gr.Number(value=-1, precision=0, label="Generation Seed (−1: random)")
                    score = gr.Checkbox(value=False, label="Compose an ABC score before audio")
                    gr.HTML('<div class="inspector-hint"><strong>RENDER NOTES</strong><span>Longer arrangements and score composition request more GPU time. A negative seed selects a new random seed.</span></div>')
            go = gr.Button("Generate Song", variant="primary", elem_id="ace-compose")
            gr.Markdown(
                "Reference audio preserves the uploaded song's melody and chords. "
                "[SheetSage2](https://huggingface.co/m-a-p/SheetSage2) performs transcription; "
                "its CC BY-NC 4.0 weights limit covers to non-commercial use.",
                elem_id="ace-fine-print",
            )
    gr.HTML(
        '<div class="bottom-player"><div class="bottom-track"><div id="ace-mini-art" class="bottom-art">AM</div>'
        '<div><strong id="ace-player-title">Untitled Session</strong><small>ACE MUSIC V1 FLASH · STEREO</small></div></div>'
        '<div class="bottom-transport"><button id="ace-transport-toggle" type="button" aria-label="Play generated audio">▶</button>'
        '<span id="ace-timecode">00:00:00:00</span></div>'
        '<div class="bottom-tools"><a id="ace-player-download" class="player-download disabled" aria-label="Download selected MP3">↓ MP3</a>'
        '<div class="monitor-volume"><button id="ace-mute" type="button" aria-label="Mute audio">VOL</button>'
        '<input id="ace-volume" type="range" min="0" max="1" step="0.01" value="0.9" aria-label="Monitor volume"></div></div></div>'
    )
    shuffle.click(example, language, [caption, lyrics])
    for button, tag in zip(tags, TAGS):
        button.click(add_tag, [caption, gr.State(tag)], caption)
    song = gr.State()
    # Landing values are loaded only. Generation starts exclusively from Generate Song.
    demo.load(
        landing_values,
        outputs=[caption, lyrics, cover, seconds, seed, score],
    )
    go.click(
        compose,
        [caption, lyrics, seconds, seed, score, cover],
        [player, status, plan, abc, file, song],
        concurrency_limit=1,
    ).then(master, song, [file, status])

demo.queue(max_size=20)

# Gradio Server exposes the custom page and a final-output API; the mounted Blocks
# app retains its native queue for progressive PCM playback and cancellation.
server = gr.Server(title="ACE Music V1 Flash")


@server.get("/", response_class=HTMLResponse)
def landing_page(view: str = ""):
    # Mobile Studio opens in the same document so the Create tap can unlock one
    # AudioContext and reuse it for live audio. Escape '<' to keep Studio's
    # script tags inside the root JavaScript string.
    studio_document = json.dumps(studio_page()).replace("<", "\\u003c")
    html = (HERE / "studio.html").read_text(encoding="utf-8")
    return html.replace("__ACE_STUDIO_DOCUMENT__", studio_document)


@server.get("/studio", response_class=HTMLResponse)
@server.get("/studio/", response_class=HTMLResponse)
def studio_page():
    config = {
        "languages": LANGUAGES,
        "tags": TAGS,
        "defaults": {
            "caption": first[0],
            "lyrics": first[1],
            "seconds": DEFAULT_SECONDS,
            "longest": LONGEST,
        },
    }
    html = (HERE / "studio_pro.html").read_text(encoding="utf-8")
    return html.replace("__ACE_CONFIG__", json.dumps(config))


@server.get("/studio/example")
def studio_example(language: str = "any"):
    caption_value, lyrics_value = example(language)
    return {"caption": caption_value, "lyrics": lyrics_value}


@server.post("/studio/cancel/{run_id}")
def cancel_studio_run(run_id: str):
    """Ask an active stream to stop and wait briefly for its generator cleanup."""
    if not run_id or len(run_id) > 100:
        return {"stopped": False}
    with RUN_LOCK:
        CANCELLED_RUNS.add(run_id)
    for _ in range(50):
        with RUN_LOCK:
            active = run_id in ACTIVE_RUNS
        if not active:
            break
        time.sleep(0.2)
    with RUN_LOCK:
        active = run_id in ACTIVE_RUNS
    return {"stopped": not active}


@server.api(name="studio_stream", concurrency_limit=1)
def api_studio_stream(caption: str, lyrics: str = "", seconds: float = DEFAULT_SECONDS,
                      seed: float = -1, score: bool = False, cover: str = "", run_id: str = "") -> dict:
    """Stream JSON-safe stereo PCM and session events to the custom Studio."""
    if run_id:
        with RUN_LOCK:
            ACTIVE_RUNS.add(run_id)
    try:
        if run_is_cancelled(run_id):
            return
        cover_path = _uploaded_cover(cover)
        if cover and not cover_path:
            raise gr.Error("Upload the reference audio through Gradio first.")
        song = None
        for chunk, status_text, plan_text, abc_text, _file, next_song in compose(
            caption, lyrics, seconds, seed, score, cover_path
        ):
            if run_is_cancelled(run_id):
                return
            if next_song:
                song = next_song
            payload = {
                "status": status_text,
                "plan": plan_text,
                "abc": abc_text,
                "done": False,
            }
            if chunk is not None:
                sample_rate, samples = chunk
                pcm = np.ascontiguousarray(samples, dtype=np.int16)
                payload.update(
                    sample_rate=int(sample_rate),
                    frames=int(len(pcm)),
                    pcm_b64=base64.b64encode(pcm.tobytes()).decode("ascii"),
                )
            yield payload
        if run_is_cancelled(run_id):
            return
        if not song:
            raise gr.Error("The song ended without an audio master.")
        paths, status_text = master(song)
        yield {
            "status": status_text,
            "done": True,
            "mp3_url": _file_url(paths[0]),
            "flac_url": _file_url(paths[1]),
        }
    finally:
        if run_id:
            with RUN_LOCK:
                ACTIVE_RUNS.discard(run_id)
                CANCELLED_RUNS.discard(run_id)


@server.api(name="export_mp4", concurrency_limit=2)
def api_export_mp4(audio: str, title: str = "") -> dict:
    """Render a social-ready square MP4 on CPU; no GPU allocation is involved."""
    import subprocess
    import textwrap

    audio_path = _uploaded_cover(audio)
    if not audio_path:
        raise gr.Error("Upload the generated track through Gradio first.")
    if os.path.getsize(audio_path) > 50 * 1024 * 1024:
        raise gr.Error("The audio file is too large for MP4 export.")
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
             "default=noprint_wrappers=1:nokey=1", audio_path],
            capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        raise gr.Error("Could not inspect the audio for MP4 export.")
    try:
        duration = float(probe.stdout.strip())
    except (TypeError, ValueError):
        duration = 0
    if probe.returncode or not 0 < duration <= LONGEST + 1:
        raise gr.Error(f"MP4 export requires valid audio no longer than {LONGEST} seconds.")
    upload_folder = Path(get_upload_folder())
    upload_folder.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix="acemusic-social-", suffix=".mp4", dir=upload_folder)
    os.close(fd)
    output = Path(filename)
    success = False
    try:
        with tempfile.TemporaryDirectory(prefix="acemusic-mp4-") as work:
            title_path = Path(work) / "title.txt"
            clean_title = "".join(ch for ch in str(title or "ACE Music") if ch.isprintable()).strip()
            lines = textwrap.wrap(clean_title, width=25)[:3] or ["ACE Music"]
            title_path.write_text("\n".join(lines), encoding="utf-8")
            fonts = [
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
                Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
            ]
            font = next((path for path in fonts if path.is_file()), None)
            filters = [
                "color=c=0x08090b:s=1080x1080:r=30[bg]",
                "[0:a:0]showwaves=s=900x320:mode=cline:rate=30:colors=0x7da2ff|0x68c7bd[wave]",
                "[bg][wave]overlay=(W-w)/2:(H-h)/2:shortest=1[video]",
            ]
            if font:
                escaped_font = str(font).replace("\\", "/").replace(":", "\\:")
                escaped_title = str(title_path).replace("\\", "/").replace(":", "\\:")
                filters.extend([
                    f"[video]drawbox=x=80:y=80:w=920:h=920:color=0x2b3852:t=2[framed]",
                    f"[framed]drawtext=fontfile={escaped_font}:text=ACE MUSIC V1 FLASH:fontcolor=0x9cb3e9:fontsize=28:x=(w-text_w)/2:y=105[brand]",
                    f"[brand]drawtext=fontfile={escaped_font}:textfile={escaped_title}:expansion=none:fontcolor=white:fontsize=54:line_spacing=14:x=(w-text_w)/2:y=170[labelled]",
                    "[labelled]drawtext=fontfile=" + escaped_font + ":text=AI GENERATED MASTER:fontcolor=0x718096:fontsize=24:x=(w-text_w)/2:y=900[final]",
                ])
            else:
                filters.append("[video]null[final]")
            filters.append("[final]format=yuv420p[v]")
            command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", audio_path,
                "-filter_complex", ";".join(filters),
                "-map", "[v]", "-map", "0:a:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "2",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                "-shortest", str(output),
            ]
            done = subprocess.run(command, capture_output=True, text=True, timeout=600)
        if done.returncode or not output.is_file() or output.stat().st_size == 0:
            log.error("MP4 export failed: {}", done.stderr[-3000:])
            raise gr.Error("Could not render the MP4 video. Please retry.")
        success = True
        return {"mp4_url": _file_url(str(output)), "status": "MP4 video ready"}
    except subprocess.TimeoutExpired:
        raise gr.Error("MP4 rendering took too long. Please retry.")
    finally:
        if not success:
            output.unlink(missing_ok=True)


@server.api(name="compose", concurrency_limit=1)
def api_compose(caption: str, lyrics: str = "", seconds: float = DEFAULT_SECONDS,
                seed: float = -1, score: bool = False, cover: str = "") -> dict:
    cover_path = _uploaded_cover(cover)
    if cover and not cover_path:
        raise gr.Error("Upload the reference audio through Gradio first.")
    paths, status = _finish_song(caption, lyrics, seconds, seed, score, cover_path)
    return {"mp3_url": _file_url(paths[0]), "flac_url": _file_url(paths[1]), "status": status}


# Register Server endpoints and fire the ZeroGPU startup hook before mounting apps.
_port_env = os.environ.get("GRADIO_SERVER_PORT")
os.environ["GRADIO_SERVER_PORT"] = "7861"
try:
    server.launch(
        prevent_thread_lock=True,
       # server_name="127.0.0.1",
      #  server_port=7861,
        quiet=True,
        show_error=False,
        ssr_mode=False,
        share=True,
    )
finally:
    if _port_env is None:
        del os.environ["GRADIO_SERVER_PORT"]
    else:
        os.environ["GRADIO_SERVER_PORT"] = _port_env
try:
    server.close()
except Exception:
    pass

# /studio is a bespoke Gradio Server page; no Gradio components are mounted there.

workflow_demo = gr.Workflow(
    graph=str(HERE / "workflow.json"),
    bind={"ace_music_compose": ace_music_compose},
)
workflow_demo.title = "ACE Music V1 Flash Workflow"

# Gradio's component endpoint passes FastAPI Request where ZeroGPU expects gr.Request.
_get_function_with_locals = gradio_utils.get_function_with_locals


@wraps(_get_function_with_locals)
def _workflow_function_with_locals(fn, blocks, event_id, in_event_listener, request, *args, **kwargs):
    if blocks is workflow_demo and isinstance(request, Request):
        request = gr.Request(request=request)
    return _get_function_with_locals(
        fn, blocks, event_id, in_event_listener, request, *args, **kwargs
    )


gradio_utils.get_function_with_locals = _workflow_function_with_locals

WORKFLOW_HEAD = """
<style>
.view-toggle { display:none !important; }
.ace-wf-tabs { display:flex; align-items:center; gap:4px; padding:4px; margin-left:10px; background:#202124; border:1px solid #34363b; border-radius:11px; }
.ace-wf-tabs a { padding:5px 15px; color:#a6a8ad; border-radius:7px; font-size:12px; font-weight:600; line-height:1.35; text-decoration:none; white-space:nowrap; }
.ace-wf-tabs a:hover { color:#fff; background:#2b2d31; }
.ace-wf-tabs a.active { color:#16171a; background:#f1f1f2; }
</style>
<script>
(() => {
  const query = new URLSearchParams(location.search);
  if (!query.has('ui')) { query.set('ui', 'canvas'); location.replace(location.pathname + '?' + query); return; }
  const tabs = '<div class="ace-wf-tabs"><a href="/">Home</a><a href="/studio">Studio</a><a class="active">Workflow</a></div>';
  new MutationObserver(() => {
    const title = document.querySelector('.toolbar-left .name-text');
    const host = title && (title.closest('.name-btn') || title);
    if (host && !host.parentElement.querySelector(':scope > .ace-wf-tabs')) host.insertAdjacentHTML('afterend', tabs);
  }).observe(document.documentElement, { childList:true, subtree:true });
})();
</script>
"""
server = gr.mount_gradio_app(server, workflow_demo, path="/workflow", head=WORKFLOW_HEAD, ssr_mode=False)

if __name__ == "__main__":
    uvicorn.run(server, host="0.0.0.0")
