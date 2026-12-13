"""ACE-Music V1 Flash — a simple song maker on the open-source ACE-Music-V1-Flash model.

The visitor picks a genre, a mood, instruments and a voice (or types an idea); an LLM on the
Hugging Face router turns that into a title, a style description and lyrics; ACE-Music-V1-Flash
then makes the song and streams it while it plays. Finished songs can be shared to a community
feed kept in a Hugging Face Storage Bucket mounted at /data.

Routes:
  /                  the page (index.html)
  /songs/<id>.mp3    a shared song, read from the bucket
  API write_song     brief -> {title, caption, lyrics}           (CPU, LLM on the HF router)
  API make_song      caption + lyrics -> streamed PCM, then MP3  (ZeroGPU)
  API community      the latest shared songs

Environment:
  HF_TOKEN             a token for the inference router (lyrics) and the model while private
  ACEJAM_LLM           the router model that writes lyrics (default openai/gpt-oss-120b:groq)
  ACEJAM_SONGS_DIR     where shared songs go (default /data/songs when /data is writable)
  ACEJAM_FAKE=1        no GPU: a synthesized placeholder song, to work on the page locally
  ACEMUSIC_REPOSITORY, ACEMUSIC_LM, ACEMUSIC_LM_BACKEND, ACEMUSIC_MODELS  as in the Flash demo
"""

import base64
import html
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from threading import Lock, Thread
import time
import uuid

# On ZeroGPU, spaces has to come before torch: it replaces CUDA outside decorated calls.
try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
from gradio.utils import get_upload_folder
from gradio_client import utils as client_utils
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
import httpx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from acemusic.audio_output import committed_pcm, write_audio  # noqa: E402
from acemusic.host.logging_setup import configure, get_logger  # noqa: E402
from acemusic.options import validate_options  # noqa: E402
from acemusic.session import Session  # noqa: E402
from acemusic.timeline import SAMPLE_RATE  # noqa: E402

configure("space")
log = get_logger("space")

FAKE = os.environ.get("ACEJAM_FAKE") == "1"
REPOSITORY = os.environ.get("ACEMUSIC_REPOSITORY", "ACE-Music/ACE-Music-V1-Flash")
LM = os.environ.get("ACEMUSIC_LM", "lm-int4")
LM_BACKEND = os.environ.get("ACEMUSIC_LM_BACKEND", "nanovllm")
LLM = os.environ.get("ACEJAM_LLM", "openai/gpt-oss-120b:groq")
if os.environ.get("SPACE_ID"):
    # TorchInductor fails under ZeroGPU's CUDA wrapper; see the Flash demo.
    os.environ.setdefault("ACEMUSIC_COMPILE", "0")

LONGEST = 180
DEFAULT_SECONDS = 30
CANCEL_SECONDS = 30
# validate_options caps caption + lyrics at 4096 characters.
TEXT_BUDGET = 4000

SONGS = Path(tempfile.gettempdir()) / "acejam-sessions"
SONGS.mkdir(parents=True, exist_ok=True)
_default_shared = Path("/data/songs") if os.access("/data", os.W_OK) else HERE / "songs"
SHARED = Path(os.environ.get("ACEJAM_SONGS_DIR") or _default_shared)
try:
    SHARED.mkdir(parents=True, exist_ok=True)
except OSError as error:
    log.warning("community songs are off: {} is not writable ({})", SHARED, error)
    SHARED = None


# ── Models ───────────────────────────────────────────────────────────────────


def model_folder() -> Path:
    """The model files. They go to the Hugging Face cache, never into the songs bucket."""
    given = os.environ.get("ACEMUSIC_MODELS")
    if given:
        return Path(given)
    from huggingface_hub import snapshot_download

    log.info("fetching {} ({}, dit, decoder)", REPOSITORY, LM)
    return Path(
        snapshot_download(REPOSITORY, allow_patterns=[f"{LM}/*", f"{LM}/**", "dit/**", "decoder/*"])
    )


MODELS = None if FAKE else model_folder()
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


def gpu_seconds(caption, lyrics, seconds, seed, *_):
    """GPU time asked for one song: about 15 s to load the models on a new GPU process and
    0.2 s per second of music (measured by the Flash demo), with a margin."""
    return int(min(300, 25 + 0.3 * float(seconds or DEFAULT_SECONDS)))


def gpu(function):
    if spaces is None:
        return function
    return spaces.GPU(duration=gpu_seconds)(function)


def describe(metadata):
    """The song's plan (tempo, key, ...) in one line."""
    if not metadata:
        return ""
    facts = [
        f"{metadata['bpm']} BPM" if metadata.get("bpm") else None,
        metadata.get("keyscale"),
        metadata.get("timesignature") and f"{metadata['timesignature']}/4",
    ]
    return " · ".join(str(fact) for fact in facts if fact)


def int16(audio):
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16)


@gpu
def compose(caption, lyrics, seconds, seed):
    """Make one song and stream it: yields dicts with ``chunk`` (int16 stereo), ``status``,
    ``plan``, and lastly ``folder``, the session folder holding ``audio.f32``."""
    try:
        options = validate_options(
            dict(
                caption=caption,
                lyrics=lyrics,
                duration=seconds,
                max_duration=LONGEST,
                seed=None if seed is None or int(seed) < 0 else int(seed),
                abc=False,
                music=True,
                fixed_window=True,
                streaming=True,
            )
        )
    except ValueError as error:
        raise gr.Error(str(error)) from error
    yield {"status": "Warming up the studio…" if loaded is None else "Starting…"}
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

    worker = Thread(target=run, name="acejam-song", daemon=True)
    worker.start()
    try:
        sent = seen = 0
        plan = ""
        status = "Planning the song…"
        while True:
            finished = not worker.is_alive()
            with session.lock:
                events = session.events[seen:]
                seen += len(events)
            for event in events:
                kind = event["event"]
                if kind in ("metadata", "metadata_preview"):
                    plan = describe(event.get("metadata")) or plan
                    status = "Composing the music…"
                elif kind == "first_pcm":
                    status = "Playing while the rest is made…"
            audio = committed_pcm(session.pcm)
            chunk = None
            if len(audio) > sent:
                chunk = int16(audio[sent:])
                sent = len(audio)
            if chunk is not None or events:
                yield {"chunk": chunk, "status": status, "plan": plan}
            if finished:
                break
            time.sleep(0.25)
    finally:
        if worker.is_alive():
            # The visitor left: stop the song before this GPU call ends.
            session.request_cancel()
            worker.join(timeout=CANCEL_SECONDS)
    worker.join()
    if failure or session.status != "complete":
        message = str(failure[0]) if failure else next(
            (event.get("message", "") for event in reversed(session.events) if event["event"] == "error"), ""
        )
        raise gr.Error(f"The song stopped: {message or session.status}")
    yield {"status": "Mastering…", "plan": plan, "folder": str(session.directory), "seed": options["seed"]}


def fake_compose(caption, lyrics, seconds, seed):
    """A placeholder song (a few chords) streamed like the real one, for local work on the page."""
    seconds = min(float(seconds or DEFAULT_SECONDS), 40)
    seed = int(seed) if int(seed) >= 0 else int(np.random.randint(0, 2**31))
    rng = np.random.default_rng(seed)
    root = 220 * 2 ** (rng.integers(0, 12) / 12)
    chords = [(0, 4, 7), (9, 12, 16), (5, 9, 12), (7, 11, 14)]
    folder = Path(tempfile.mkdtemp(prefix="fake-", dir=SONGS))
    yield {"status": "Warming up the studio…"}
    time.sleep(1.5)
    yield {"status": "Planning the song…", "plan": "96 BPM · A minor · 4/4"}
    time.sleep(1)
    step = 2.0
    t = 0.0
    with open(folder / "audio.f32", "wb") as out:
        while t < seconds:
            n = int(step * SAMPLE_RATE)
            time_axis = t + np.arange(n) / SAMPLE_RATE
            chord = chords[int(t // 2) % len(chords)]
            wave = sum(np.sin(2 * np.pi * root * 2 ** (s / 12) * time_axis) for s in chord) / 6
            beat = np.exp(-((time_axis * 1.6) % 1) * 18) * np.sin(2 * np.pi * 55 * time_axis) * 0.6
            env = np.minimum(1, np.minimum(time_axis, seconds - time_axis) * 2)
            mono = ((wave + beat) * env).astype("<f4")
            stereo = np.stack([mono, mono * 0.9], axis=1)
            out.write(stereo.tobytes())
            out.flush()
            t += step
            yield {"chunk": int16(stereo), "status": "Playing while the rest is made…", "plan": "96 BPM · A minor · 4/4"}
            time.sleep(0.8)
    yield {"status": "Mastering…", "folder": str(folder), "seed": seed}


def master(folder) -> tuple[Path, float]:
    """The listening MP3 (loudness and soft clip as in the service), written on the CPU."""
    audio = np.asarray(committed_pcm(Path(folder) / "audio.f32"))
    upload_folder = Path(get_upload_folder())
    upload_folder.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix="acejam-", suffix=".mp3", dir=upload_folder)
    os.close(fd)
    write_audio(audio, Path(filename), "mp3")
    return Path(filename), len(audio) / SAMPLE_RATE


def file_url(path) -> str:
    return f"/gradio_api/file={client_utils.encode_file_path(str(path))}"


# ── Lyrics (LLM on the Hugging Face inference router) ────────────────────────

LENGTHS = {
    30: "[Intro], [Verse] (4 lines), [Chorus] (4 lines), [Outro]",
    60: "[Intro], [Verse 1] (4-6 lines), [Chorus] (4 lines), [Verse 2] (4 lines), [Chorus], [Outro]",
    120: "[Intro], [Verse 1], [Pre-Chorus], [Chorus], [Verse 2], [Chorus], [Bridge], [Chorus], [Outro]",
    180: "[Intro], [Verse 1], [Pre-Chorus], [Chorus], [Verse 2], [Pre-Chorus], [Chorus], [Bridge], [Solo], [Chorus], [Outro]",
}

WRITER = """You are a hit songwriter and music producer. From a short brief, write a complete song \
specification for a text-to-music model. Reply with ONE JSON object and nothing else:

{"title": "...", "caption": "...", "lyrics": "..."}

- title: short, catchy, at most 5 words, in the vocal language.
- caption: in English, 50 to 110 words. A vivid production description: genre and sub-genre, \
mood, tempo feel, the lead and supporting instruments, drums and bass, the vocal type and \
delivery, the mix, and how the energy evolves. Weave in every genre, mood and instrument of the \
brief. No artist names.
- lyrics: the song, with section tags on their own line. Each tag may name the arrangement, e.g. \
"[Chorus - Full Band, Stacked Harmonies]". Use this structure: {structure}. Leave an empty line \
between sections. {vocals}
"""

LANGUAGE_NAMES = {
    "en": "English", "fr": "French", "es": "Spanish", "de": "German", "it": "Italian",
    "pt": "Portuguese", "ja": "Japanese", "ko": "Korean", "zh": "Chinese",
}


def structure_for(seconds: float) -> str:
    key = min(LENGTHS, key=lambda length: abs(length - float(seconds or DEFAULT_SECONDS)))
    return LENGTHS[key]


def vocals_rule(instrumental: bool, language: str) -> str:
    if instrumental:
        return (
            "This is an INSTRUMENTAL: no sung words at all. Write only the section tags, each "
            "naming its instruments, e.g. \"[Verse - Piano Melody, Soft Drums]\"."
        )
    return f"Write the sung lines in {LANGUAGE_NAMES.get(language, 'English')}. Keep lines short and singable."


def parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON in the reply")
    return json.loads(match.group(0))


def ask_llm(system: str, user: str) -> dict:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set")
    response = httpx.post(
        "https://router.huggingface.co/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "model": LLM,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": 3000,
            "temperature": 0.9,
        },
        timeout=90,
    )
    response.raise_for_status()
    return parse_json(response.json()["choices"][0]["message"]["content"])


def fallback_song(brief: str, instrumental: bool, seconds: float) -> dict:
    """Without the LLM: the brief as the caption and bare section tags."""
    sections = re.findall(r"\[[^\]]+\]", structure_for(seconds))
    return {
        "title": "Untitled",
        "caption": brief,
        "lyrics": "\n\n".join(sections) if instrumental else "",
    }


def clean(text, limit):
    return re.sub(r"\n{3,}", "\n\n", str(text or "").strip())[:limit]


# ── Community feed (the bucket at /data, read once, then kept in memory) ─────

FEED = []
BY_ID = {}
FEED_LOCK = Lock()
SONG_ID = re.compile(r"^[0-9a-f]{12}$")


def load_feed():
    if SHARED is None:
        return
    for meta_path in SHARED.glob("*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (meta_path.parent / "song.mp3").is_file():
                meta.setdefault("page_url", f"/song/{meta['id']}")
                FEED.append(meta)
                BY_ID[meta["id"]] = meta
        except Exception:
            continue
    FEED.sort(key=lambda song: song.get("created_at", ""), reverse=True)
    log.info("community feed: {} songs in {}", len(FEED), SHARED)


load_feed()


def share(mp3: Path, meta: dict) -> dict | None:
    if SHARED is None:
        return None
    song_id = uuid.uuid4().hex[:12]
    folder = SHARED / song_id
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(mp3, folder / "song.mp3")
    meta = {**meta, "id": song_id, "audio_url": f"/songs/{song_id}.mp3", "page_url": f"/song/{song_id}",
            "model": REPOSITORY, "created_at": datetime.now(timezone.utc).isoformat()}
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    with FEED_LOCK:
        FEED.insert(0, meta)
        BY_ID[song_id] = meta
    return meta


# Finished songs not shared yet, by run id: the visitor can still publish one with its Share
# button. Only the server's own record is published, never details sent by the page.
RECENT = {}
RECENT_LOCK = Lock()


def remember(run_id: str, mp3: Path, meta: dict):
    if not run_id:
        return
    with RECENT_LOCK:
        RECENT[run_id] = (mp3, meta)
        while len(RECENT) > 300:
            RECENT.pop(next(iter(RECENT)))


# ── Server ───────────────────────────────────────────────────────────────────

RUN_LOCK = Lock()
ACTIVE_RUNS = set()
CANCELLED_RUNS = set()


def cancelled(run_id):
    with RUN_LOCK:
        return run_id in CANCELLED_RUNS


app = gr.Server(title="ACE-Music V1 Flash")


@app.get("/", response_class=HTMLResponse)
def page():
    return (HERE / "index.html").read_text(encoding="utf-8")


@app.get("/songs/{name}")
def shared_song(name: str):
    song_id = name.removesuffix(".mp3")
    path = SHARED / song_id / "song.mp3" if SHARED and SONG_ID.match(song_id) else None
    if not path or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="audio/mpeg", headers={"Cache-Control": "public, max-age=86400"})


def site_origin(request: Request) -> str:
    host = (os.environ.get("SPACE_HOST") or "").split(",")[0].strip()
    if host:
        return f"https://{host}"
    return str(request.base_url).rstrip("/")


@app.get("/song/{song_id}", response_class=HTMLResponse)
def song_page(song_id: str, request: Request):
    """One shared song: player, prompt, style, lyrics and settings, with link previews."""
    with FEED_LOCK:
        meta = BY_ID.get(song_id) if SONG_ID.match(song_id) else None
    if not meta:
        raise HTTPException(404, "This song does not exist or is no longer shared.")
    origin = site_origin(request)
    page = f"{origin}/song/{song_id}"
    summary = meta.get("prompt") or meta.get("caption") or ""
    description = (summary[:180] + "…") if len(summary) > 180 else summary
    fill = {
        "__TITLE__": html.escape(meta.get("title") or "Untitled"),
        "__DESCRIPTION__": html.escape(description or "A song made with ACE-Music V1 Flash"),
        "__PAGE_URL__": html.escape(page),
        "__AUDIO_URL__": html.escape(origin + meta["audio_url"]),
        # JSON inside <script>: no "</" can close the tag early.
        "__SONG_JSON__": json.dumps(meta, ensure_ascii=False).replace("</", "<\\/"),
    }
    out = (HERE / "song.html").read_text(encoding="utf-8")
    for key, value in fill.items():
        out = out.replace(key, value)
    return out


@app.post("/cancel/{run_id}")
def cancel(run_id: str):
    if not run_id or len(run_id) > 100:
        return {"stopped": False}
    with RUN_LOCK:
        CANCELLED_RUNS.add(run_id)
    for _ in range(50):
        with RUN_LOCK:
            if run_id not in ACTIVE_RUNS:
                return {"stopped": True}
        time.sleep(0.2)
    return {"stopped": False}


@app.api(name="write_song", concurrency_limit=8)
def write_song(brief: str, instrumental: bool = False, language: str = "en",
               seconds: float = DEFAULT_SECONDS, lyrics: str = "") -> dict:
    """Turn the visitor's picks into {title, caption, lyrics}. Lyrics the visitor wrote are kept."""
    brief = clean(brief, 1500)
    if not brief:
        raise gr.Error("Pick a style or describe your song first.")
    own = clean(lyrics, 3000)
    system = WRITER.replace("{structure}", structure_for(seconds)).replace(
        "{vocals}", vocals_rule(instrumental, language)
    )
    user = f"Brief: {brief}"
    if own:
        user += f"\n\nThe lyrics are already written; return them unchanged in \"lyrics\":\n{own}"
    try:
        song = ask_llm(system, user)
    except Exception as error:
        log.warning("lyrics LLM failed, using the brief as is: {}", error)
        song = fallback_song(brief, instrumental, seconds)
    title = clean(song.get("title"), 80).strip("\"'") or "Untitled"
    caption = clean(song.get("caption"), 1200) or brief
    words = own or clean(song.get("lyrics"), TEXT_BUDGET - len(caption))
    return {"title": title, "caption": caption, "lyrics": words}


@app.api(name="make_song", concurrency_limit=1, concurrency_id="gpu")
def make_song(caption: str, lyrics: str = "", seconds: float = DEFAULT_SECONDS, seed: float = -1,
              title: str = "", tags: str = "", community: bool = True, run_id: str = "",
              prompt: str = "", vocals: str = "", language: str = "") -> dict:
    """Stream the song as base64 int16 stereo PCM, then give the MP3 (and its community entry)."""
    seconds = min(max(float(seconds or DEFAULT_SECONDS), 10), LONGEST)
    caption = clean(caption, 1200)
    lyrics = clean(lyrics, TEXT_BUDGET - len(caption))
    if run_id:
        with RUN_LOCK:
            ACTIVE_RUNS.add(run_id)
    try:
        folder = None
        plan = ""
        used_seed = None
        generator = fake_compose if FAKE else compose
        for update in generator(caption, lyrics, seconds, seed):
            if cancelled(run_id):
                return
            folder = update.get("folder") or folder
            used_seed = update.get("seed", used_seed)
            plan = update.get("plan") or plan
            payload = {"status": update.get("status", ""), "plan": plan, "done": False}
            chunk = update.get("chunk")
            if chunk is not None:
                payload.update(
                    sample_rate=SAMPLE_RATE,
                    frames=int(len(chunk)),
                    pcm_b64=base64.b64encode(np.ascontiguousarray(chunk).tobytes()).decode("ascii"),
                )
            yield payload
        if not folder:
            raise gr.Error("The song ended without audio.")
        mp3, length = master(folder)
        result = {"status": "Done", "plan": plan, "done": True, "mp3_url": file_url(mp3), "seconds": length}
        details = {"title": clean(title, 80) or "Untitled", "prompt": clean(prompt, 600),
                   "caption": caption, "lyrics": lyrics, "tags": clean(tags, 200), "plan": plan,
                   "duration": round(length, 1), "vocals": clean(vocals, 20),
                   "language": "" if vocals == "none" else clean(language, 8), "seed": used_seed}
        if community:
            try:
                meta = share(mp3, details)
                if meta:
                    result["community"] = meta
            except Exception as error:
                log.warning("sharing failed: {}", error)
        if "community" not in result:
            remember(run_id, mp3, details)
        yield result
    finally:
        if run_id:
            with RUN_LOCK:
                ACTIVE_RUNS.discard(run_id)
                CANCELLED_RUNS.discard(run_id)


@app.api(name="publish_song", concurrency_limit=4)
def publish_song(run_id: str) -> dict:
    """Share a song this visitor made but did not share yet; gives its community entry."""
    with RECENT_LOCK:
        recent = RECENT.pop(run_id, None)
    if not recent:
        raise gr.Error("This song can no longer be shared. Make it again with Share on.")
    mp3, details = recent
    if not mp3.is_file():
        raise gr.Error("This song's file is gone. Make it again with Share on.")
    meta = share(mp3, details)
    if not meta:
        raise gr.Error("Sharing is off on this Space.")
    return meta


# The page's own endpoints stay callable but are not offered to agents as MCP tools: Gradio's MCP
# server lists only functions whose _mcp_type is unset or "tool".
write_song._mcp_type = make_song._mcp_type = publish_song._mcp_type = "page"


def public_url(path: str) -> str:
    """An absolute URL for agents, which do not know the Space's address."""
    host = (os.environ.get("SPACE_HOST") or "").split(",")[0].strip()
    return f"https://{host}{path}" if host else path


@app.api(name="create_song", concurrency_limit=1, concurrency_id="gpu", time_limit=600)
def create_song(description: str, vocals: str = "female", language: str = "en",
                seconds: float = DEFAULT_SECONDS, lyrics: str = "", share: bool = False) -> dict:
    """Create a full song from a plain-language description: writes the title and lyrics, then
    produces the music with ACE-Music-V1-Flash and returns a link to the MP3.

    Args:
        description: What the song should sound like: genre, mood, instruments, story. E.g. "epic chiptune boss fight with 8-bit leads and heavy drums".
        vocals: "female", "male", "duet" or "none" for an instrumental.
        language: Language of the sung lyrics, as a two-letter code (en, fr, es, de, it, pt, ja, ko, zh).
        seconds: Length of the song in seconds, from 10 to 180.
        lyrics: Optional lyrics to sing, with section tags like [Verse] and [Chorus]. Written for you when empty.
        share: Also publish the song to the public community feed of this Space.

    Returns:
        A dict with title, lyrics, plan (tempo and key), seconds, mp3_url and, when shared, page_url (a page for the song with its player, prompt and lyrics).
    """
    voices = {"female": "female lead vocals", "male": "male lead vocals",
              "duet": "male and female duet vocals", "none": "instrumental, no vocals"}
    vocals = vocals if vocals in voices else "female"
    instrumental = vocals == "none"
    brief = f"{clean(description, 1200)}\nVocals: {voices[vocals]}."
    song = write_song(brief, instrumental, language, seconds, lyrics)
    result = None
    for update in make_song(song["caption"], song["lyrics"], seconds, -1, song["title"],
                            "Agent", share, "", clean(description, 600), vocals, language):
        result = update
    if not result or not result.get("done"):
        raise gr.Error("The song did not finish.")
    shared = result.get("community")
    answer = {
        "title": song["title"],
        "lyrics": song["lyrics"],
        "plan": result.get("plan", ""),
        "seconds": round(result.get("seconds", 0), 1),
        "mp3_url": public_url(shared["audio_url"] if shared else result["mp3_url"]),
    }
    if shared:
        answer["page_url"] = public_url(shared["page_url"])
    return answer


@app.api(name="community", concurrency_limit=8)
def community(limit: float = 48) -> list:
    """List the latest songs shared to the community feed of this Space, newest first.

    Args:
        limit: How many songs to return, at most 120.
    """
    with FEED_LOCK:
        return FEED[: max(1, min(int(limit), 120))]


if __name__ == "__main__":
    app.launch(ssr_mode=False, show_error=True, mcp_server=True)
