"""Run the song pipeline with every model inside this process.

The service runs the language model and the audio models as resident processes that speak
JSON lines over pipes (``acemusic/process.py``). A ZeroGPU Space has a GPU only inside a
function decorated with ``@spaces.GPU``, and only in that process, so here each model runs
in a thread of the process that has the GPU. The threads speak the same messages as the
processes, through queues, so ``acemusic.pipeline.Pipeline`` drives them unchanged.
"""

import json
import os
from pathlib import Path
from queue import Queue
from threading import Lock, RLock, Thread
import traceback

from acemusic.backend.audio import audio_handler
from acemusic.host.logging_setup import get_logger
from acemusic.pipeline import Pipeline
from acemusic.process import Worker

log = get_logger("space")


def serialize_autotuning():
    """One Triton autotuned launch at a time in this process.

    Triton's ``Autotuner`` keeps the arguments of the launch it is tuning on the kernel object
    (``nargs``) and clears them when it is done. Here the language model's prefill and the
    DiT's condition encoder run ``fla``'s gated delta rule in two threads; when both tune the
    same kernel (on a GPU process without an autotuning cache) one reads ``nargs`` the other
    has just cleared, and the song fails with "'NoneType' object is not a mapping". The
    service never meets this: its models run in separate processes. The lock is re-entrant
    because ``fla``'s autotuner calls Triton's from its own ``run``.
    """
    try:
        from triton.runtime import autotuner
    except ImportError:
        return
    if getattr(autotuner.Autotuner.run, "serialized", False):
        return
    lock = RLock()
    run = autotuner.Autotuner.run

    def locked(self, *args, **kwargs):
        with lock:
            return run(self, *args, **kwargs)

    locked.serialized = True
    autotuner.Autotuner.run = locked


def plain(message):
    """The message as it would arrive through a pipe: JSON types only, nothing shared."""
    return json.loads(json.dumps(message, ensure_ascii=False))


class Running:
    """Stands in for ``subprocess.Popen`` where the pipeline asks whether a worker exited."""

    def __init__(self, thread):
        self.thread = thread

    def poll(self):
        return None if self.thread.is_alive() else 0


class ThreadWorker(Worker):
    """A resident model in a thread, with the reading side of ``acemusic.process.Worker``.

    ``serve(put, requests)`` publishes its readiness, then answers each request taken from
    ``requests`` until it takes ``None``. ``control`` applies a control message (a cancel) at
    once, as the process's stdin reader does while a job is running.
    """

    def __init__(self, name, serve, *, control=None):
        self.name = name
        self.on_load = None
        self.quiet = True
        self.tee = None
        self.ready = None
        self.writing = Lock()
        self.control = control
        self.requests = Queue()
        self.replies = Queue()
        self.thread = Thread(target=self.run, args=(serve,), name=f"acemusic-{name}", daemon=True)
        self.process = Running(self.thread)
        self.thread.start()

    def run(self, serve):
        try:
            serve(self.replies.put, self.requests)
        except BaseException as error:
            traceback.print_exc()
            self.replies.put({"event": "error", "error": f"{type(error).__name__}: {error}", "message": str(error)})
        finally:
            self.replies.put(None)

    def read(self):
        reply = self.replies.get()
        if reply is None:
            # Every later read must fail the same way rather than wait for a reply that will not come.
            self.replies.put(None)
            raise RuntimeError(f"the {self.name} model stopped")
        return reply

    def send(self, request):
        if "control" in request:
            if self.control is not None:
                self.control(plain(request))
            return
        self.wait_ready()
        self.requests.put(plain(request))

    def detach(self):
        pass

    def close(self):
        self.requests.put(None)
        self.thread.join(timeout=60)


def serve_language_model(model, backend):
    """The job loop of ``acemusic.lm.stages.serve`` over queues."""

    def serve(put, requests):
        def emit(event, **values):
            put(plain({"event": event, **values}))

        emit(
            "ready",
            worker="lm",
            apc=False,
            backend=backend,
            weight_precision=model.weight_precision,
            loop_depth=2,
            max_batch=model.max_batch,
        )
        while (request := requests.get()) is not None:
            request.pop("_warmup", None)
            try:
                emit("result", **model.run(request, emit))
            except Exception as error:
                traceback.print_exc()
                emit("error", message=str(error))

    return serve


def serve_audio(handle, device):
    """The request loop of ``acemusic.backend.audio.serve_requests`` over queues."""

    def serve(put, requests):
        put({"ready": "audio", "backend": "pytorch", "device": str(device)})
        while (request := requests.get()) is not None:
            request.pop("_warmup", None)
            try:
                put(plain({"result": handle(request)}))
            except Exception as error:
                traceback.print_exc()
                put({"error": str(error)})

    return serve


class Models:
    """The language model, the DiT and the audio decoder, loaded once onto one device.

    ``lm_backend`` is ``nanovllm`` (the captured-graph runtime: PyTorch and Triton only) or
    ``transformers`` (the portable baseline). vLLM is not offered: it starts its own engine
    processes, and on ZeroGPU only this process has the GPU.
    """

    def __init__(self, models: Path, *, lm: str = "lm-int4", lm_backend: str = "nanovllm"):
        import torch

        from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
        from acemusic.backend.pytorch.dit import AceMusicFlashDiT
        from acemusic.backend.pytorch.worker import select_device, take_turns

        serialize_autotuning()
        self.device = select_device(None)
        self.lm_backend = lm_backend
        log.info("loading the models from {} onto {}", models, self.device)
        dit = AceMusicFlashDiT(models / "dit", device=self.device)
        decoder = AceMusicFlashAudioDecoder(models / "decoder", device=self.device)
        if self.device.type == "cuda" and os.environ.get("ACEMUSIC_LOW_VRAM") == "1":
            # A card that cannot hold both audio models: they take turns, as in the service.
            dit, decoder = take_turns(dit, decoder, self.device)
        self.audio = torch.inference_mode()(
            audio_handler(
                dit,
                decoder,
                backend="pytorch",
                to_array=lambda values: torch.from_numpy(values).to(self.device),
                to_numpy=lambda values: torch.as_tensor(values).float().cpu().numpy(),
            )
        )
        if lm_backend == "nanovllm":
            from acemusic.backend.pytorch.lm_nanovllm import AceMusicFlashNanoVLLMLM

            self.lm = AceMusicFlashNanoVLLMLM(models / lm)
        elif lm_backend == "transformers":
            from acemusic.backend.pytorch.lm_transformers import AceMusicFlashTransformersLM

            self.lm = AceMusicFlashTransformersLM(models / lm)
        else:
            raise ValueError(f"unknown language model backend {lm_backend!r}: use nanovllm or transformers")
        log.success("models ready: language model {} ({}), audio on {}", lm, self.lm.weight_precision, self.device)

    def close(self):
        self.lm.close()


class InProcessPipeline(Pipeline):
    """``Pipeline`` with its model processes replaced by threads over ``models``."""

    def __init__(self, models: Models, logs: Path):
        self.models = models
        super().__init__({"lm": ["in-process"], "audio": ["in-process"]}, logs, quiet=True)

    def start(self, *names):
        if "lm" in names and "lm" not in self.workers:
            lm = self.models.lm
            self.workers["lm"] = ThreadWorker(
                "lm", serve_language_model(lm, self.models.lm_backend), control=lm.controls.apply
            )
        if ("dit" in names or "decoder" in names) and "dit" not in self.workers:
            audio = ThreadWorker("audio", serve_audio(self.models.audio, self.models.device))
            self.workers["dit"] = self.workers["decoder"] = audio
