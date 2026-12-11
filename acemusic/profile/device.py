"""Inspect the worker environments without importing a GPU framework into the coordinator."""

from copy import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from ..backend import BITS_SCHEME, checkpoint_scheme, converted_drafter
from ..backend.vllm_budget import budget as vllm_budget
from ..host.logging_setup import get_logger
from ..process import NO_WINDOW
from ..backend.cpp.engine import AUDIO_PROGRAM, DATA, LM_PROGRAM, program_directory
from ..host.encoding import child_environment

log = get_logger("profile")


def cpp_program(name):
    """The installed C++ program, or the place a package would put it when none is installed.

    The names already carry the platform's suffix. A missing program is reported with the
    other missing files of a route, so this returns a path instead of raising.
    """
    try:
        return program_directory(name) / name
    except FileNotFoundError:
        return DATA / "cpp" / name


def output(command, timeout=6, environment=None):
    try:
        return subprocess.check_output(
            command,
            timeout=timeout,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
            creationflags=NO_WINDOW,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


# System and worker Pythons can differ. Query packages and the actual torch device in
# the selected interpreter; exiting the probe releases any device context it acquired.
PROBE = """
import json, os, sys
from importlib.metadata import PackageNotFoundError, version
packages = {}
for name in ('mlx', 'mlx-lm', 'mlx-dspark', 'torch', 'vllm', 'numpy'):
    try:
        packages[name] = version(name)
    except PackageNotFoundError:
        pass
gpu = {}
if 'torch' in packages and sys.argv[1] == 'gpu':
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            gpu = dict(name=p.name, total_mib=p.total_memory // 2**20,
                       runtime='rocm' if torch.version.hip else 'cuda',
                       runtime_version=torch.version.hip or torch.version.cuda,
                       uuid=str(getattr(p, 'uuid', '') or ''))
            mask = os.environ.get('HIP_VISIBLE_DEVICES' if torch.version.hip else 'CUDA_VISIBLE_DEVICES')
            if torch.version.hip and not mask:
                mask = os.environ.get('ROCR_VISIBLE_DEVICES')
            visible = mask.split(',') if mask else []
            gpu['adapters'] = [
                dict(name=torch.cuda.get_device_name(i), total_mib=torch.cuda.get_device_properties(i).total_memory // 2**20,
                     selector=visible[i].strip() if i < len(visible) else str(i))
                for i in range(torch.cuda.device_count())
            ]
    except Exception:
        pass
print(json.dumps(dict(python=sys.version.split()[0], packages=packages, gpu=gpu)))
"""


def environment(python, gpu):
    lines = output(
        [python, "-c", PROBE, "gpu" if gpu else "packages"], timeout=45, environment=child_environment()
    ).splitlines()
    try:
        return json.loads(lines[-1])
    except (IndexError, ValueError):
        return {"packages": {}, "gpu": {}, "probe_error": f"Could not inspect {python}"}


def detect(args):
    apple = sys.platform == "darwin" and platform.machine() == "arm64"
    audio = environment(args.audio_python, not apple)
    ar = audio if args.ar_python == args.audio_python else environment(args.ar_python, False)
    gpu = audio["gpu"].copy()
    if apple:
        displays = output(["system_profiler", "SPDisplaysDataType", "-json"])
        names = [d.get("sppci_model") for d in json.loads(displays or "{}").get("SPDisplaysDataType", [])]
        gpu.update(name=next(filter(None, names), "Apple Silicon"), runtime="metal")
    elif not gpu:
        # GGUF inference can use the GPU even with no torch environment installed.
        selector = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        info = output(
            ["nvidia-smi", "--id", selector, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
        )
        if info:
            name, _, capacity = info.partition(",")
            gpu.update(
                name=name.strip(), runtime="cuda", total_mib=int(capacity) if capacity.strip().isdigit() else None
            )
        elif cards := amd_cards():
            gpu.update(name="AMD GPU", runtime="rocm")
            if len(cards) == 1:
                try:
                    gpu["total_mib"] = int((cards[0] / "mem_info_vram_total").read_text()) // 2**20
                except (OSError, ValueError):
                    pass
        elif sys.platform == "win32":
            name = output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
                timeout=10,
            )
            gpu.update(name=name or None)
    if gpu.get("runtime") == "cuda":
        gpu["driver"] = output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).splitlines()[:1]
    try:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2**20
    except (AttributeError, OSError, ValueError):
        ram = None
        if sys.platform == "win32":
            value = output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
                ]
            )
            ram = int(value) // 2**20 if value.isdigit() else None
    if apple:
        gpu["total_mib"] = ram
    root = Path(__file__).resolve().parents[2]
    revision = output(["git", "-C", str(root), "rev-parse", "HEAD"]) if (root / ".git").exists() else ""
    modified = (
        bool(output(["git", "-C", str(root), "status", "--porcelain", "--", "acemusic", "src/cpp", "rust"]))
        if revision
        else None
    )
    # An installed wheel or two working trees at the same commit can contain different code.
    package = Path(__file__).resolve().parents[1]
    source = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        source.update(path.relative_to(package).as_posix().encode() + b"\0" + path.read_bytes())
    return dict(
        system=platform.system(),
        os_version=platform.platform(),
        arch=platform.machine(),
        ram_mib=ram,
        gpu=gpu,
        unified_memory=apple,
        ar_environment=ar,
        audio_environment=audio,
        revision=revision or None,
        modified_source=modified,
        python_source_sha256=source.hexdigest(),
    )


def amd_cards():
    return [
        path
        for path in sorted(Path("/sys/class/drm").glob("card[0-9]*/device"))
        if (path / "vendor").is_file() and (path / "vendor").read_text().strip() == "0x1002"
    ]


def routes(args, device):
    """The audio backend the benchmark measures: the native one, else the C++ programs.

    PyTorch renders the DiT and the decoder where torch sees a CUDA or ROCm device, and MLX
    does on Apple silicon. The C++ audio programs are several times slower on the same card,
    so a run only measures them when the native route cannot start, and says why.
    """
    if args.commands:
        return ["configured"]
    if args.backend:
        return [args.backend]
    preferred = "mlx" if device["unified_memory"] else "pytorch"
    if not device["unified_memory"] and device["gpu"].get("runtime") not in ("cuda", "rocm"):
        log.info("No CUDA or ROCm device: the benchmark measures the C++ audio programs")
        return ["cpp"]
    # Probe installed weights and runtimes without loading a model. A second
    # set of GGUF files never adds a benchmark to a usable native route.
    missing = None
    for bits in (4, 8, 16):
        try:
            configuration(args, device, preferred, bits)
            return [preferred]
        except Unavailable as error:
            missing = missing or error
            continue
    log.warning(
        "The {} audio backend cannot start ({}); the benchmark falls back to the C++ "
        "programs, whose DiT and decoder are much slower",
        preferred,
        missing,
    )
    return ["cpp"]


class Unavailable(Exception):
    """A required local weight, executable or worker environment is missing."""


def language_model_for(backend, device):
    """Which program samples the music tokens for this audio backend on this machine.

    The C++ audio programs bring their own language model and MLX its own; the PyTorch path
    uses vLLM when the worker environment has it, else the captured-graph runtime, which
    needs only the released weights and PyTorch. llama.cpp is the last fallback: it needs a
    C++ build and converted GGUF files before it starts.
    """
    if backend in ("cpp", "mlx"):
        return backend
    packages = device["ar_environment"]["packages"]
    if "vllm" in packages:
        return "vllm"
    if "torch" in packages:
        return "nanovllm"
    return "cpp"


def configuration(args, device, backend, bits):
    """Resolve real weights for this cell. Missing variants may never fall back to BF16."""
    config = copy(args)
    config.backend = backend
    config.staged = False
    config.bits = bits
    config.audio_device = args.audio_device if args.backend == backend else None
    # A cpp route pairs with acemusic-lm; the frameworks' routes keep their own runtime.
    config.lm_backend = None if backend == "cpp" else "mlx" if backend == "mlx" else "vllm"
    config.target = args.target or args.models / "lm"
    config.dit = args.dit or args.models / "dit"
    config.decoder = args.decoder or args.models / "decoder"
    env = {}
    label = {4: "INT4", 8: "INT8", 16: "BF16", None: "configured"}[bits]
    required = []
    metadata_extra = {}
    if backend == "configured":
        return config, env, {"format": label, "commands": str(args.commands)}
    if backend == "cpp":
        folder = args.models / "gguf"
        filename = {4: "lm-Q4_K_M.gguf", 8: "lm-Q8_0.gguf", 16: "lm.gguf"}[bits]
        label = {4: "Q4_K_M", 8: "Q8_0", 16: "F16"}[bits]
        config.lm_backend = "cpp"
        programs = [cpp_program(name) for name in (LM_PROGRAM, AUDIO_PROGRAM)]
        required = [
            *programs,
            folder / filename,
            folder / "lm.gguf",
            folder / "dit.gguf",
            folder / "decoder.gguf",
        ]
        weights = folder / filename
        # The same choice the executor makes: the quantized draft model unless 16 bits asked.
        drafter = converted_drafter(folder, bits)
    else:
        ar = device["ar_environment"]["packages"]
        audio = device["audio_environment"]["packages"]
        if backend == "mlx":
            if not ({"mlx", "mlx-dspark", "mlx-lm"} <= ar.keys() and "mlx" in audio):
                raise Unavailable("MLX worker environment is missing")
            config.drafter = args.drafter or args.models / "drafter"
            required.append(config.drafter / "model.safetensors")
            label = f"affine INT{bits}, group 64" if bits < 16 else "BF16"
        elif "vllm" in ar and device["audio_environment"]["gpu"]:
            config.lm_backend = "vllm"
            targets = list(dict.fromkeys([config.target, args.models / (f"lm-int{bits}" if bits < 16 else "lm")]))
            config.target = next(
                (p for p in targets if (p / "config.json").is_file() and checkpoint_scheme(p) == BITS_SCHEME[bits]),
                None,
            )
            if config.target is None:
                raise Unavailable(f"No installed {label} LM checkpoint in {', '.join(map(str, targets))}")
            config.bits = None  # vLLM reads packed tensors from --target.
            label = f"compressed-tensors INT{bits}" if bits < 16 else "BF16"
            total = device["gpu"].get("total_mib")
            if total:
                # The audio models share the card: the plan's budget for its size, whatever the
                # executor was started with (a service on another runtime passes none, and the
                # worker's old default was vLLM owning the card).
                kv_cache, share = vllm_budget(total * 1024**2)
                config.kv_cache_memory_bytes = min(config.kv_cache_memory_bytes or kv_cache, kv_cache)
                if config.gpu_memory_utilization is None:
                    config.gpu_memory_utilization = share
            if total and total <= 12 * 1024:
                # Leave space for audio as in the 8/10 GiB measurements in backend/README.md.
                env["ACEMUSIC_LOW_VRAM"] = "1"
                if total <= 10 * 1024 and config.drafter is None:
                    env["ACEMUSIC_SPLIT_VOCAB"] = "1"
        elif device["audio_environment"]["gpu"] and "torch" in ar:
            # No vLLM build for this card: the captured-graph runtime samples the music tokens
            # from the released checkpoint at the width --bits names, and PyTorch renders the
            # audio. The weights it needs are named at the end, like the other Python routes.
            config.lm_backend = "nanovllm"
            label = f"INT{bits}" if bits < 16 else "BF16"
            # Prefer a checkpoint already packed at this width, the way the vLLM route above
            # does. The captured-graph runtime reads a pack-quantized checkpoint at the width
            # it was written with and refuses a --bits that repeats it, so without this the
            # profile can only measure runtime packing of the bfloat16 release -- the slower
            # of the two, which makes the row understate the machine. Sixteen bits keeps its
            # explicit --bits: an unset width lets the runtime fall back to its four-bit
            # default on a bfloat16 checkpoint.
            packed = None
            for candidate in dict.fromkeys([config.target, args.models / f"lm-int{bits}"]) if bits < 16 else ():
                try:
                    if (candidate / "config.json").is_file() and checkpoint_scheme(candidate) == BITS_SCHEME[bits]:
                        packed = candidate
                        break
                except (OSError, ValueError):
                    # A config.json this route cannot read is simply not a packed checkpoint:
                    # the bfloat16 release stays the target and --bits packs it at runtime.
                    continue
            if packed is not None:
                config.target = packed
                config.bits = None
                label = f"compressed-tensors INT{bits}"
        elif device["audio_environment"]["gpu"]:
            # Neither vLLM nor torch: llama.cpp samples the music tokens from the converted
            # GGUF and PyTorch renders the audio.
            config.lm_backend = "cpp"
            folder = args.models / "gguf"
            filename = {4: "lm-Q4_K_M.gguf", 8: "lm-Q8_0.gguf", 16: "lm.gguf"}[bits]
            label = {4: "Q4_K_M", 8: "Q8_0", 16: "F16"}[bits]
            program = cpp_program(LM_PROGRAM)
            weights = folder / filename
            # The same choice the executor makes: the quantized draft model unless 16 bits asked.
            drafter = converted_drafter(folder, bits)
            required.extend(
                [
                    weights,
                    program,
                    # The executor names a missing model folder before it starts a worker.
                    config.dit / "config.json",
                    config.decoder / "config.json",
                ]
            )
            metadata_extra = {"executables": {program.name: hashlib.sha256(program.read_bytes()).hexdigest()}}
        else:
            raise Unavailable("CUDA/ROCm torch is required for the PyTorch audio models")
        if config.lm_backend != "cpp":
            weights = config.target / "model.safetensors"
            drafter = config.drafter
            required.extend(
                [
                    weights,
                    config.target / "loop/weights.safetensors",
                    config.dit / "weights.safetensors",
                    config.decoder,
                ]
            )
    for path in required:
        if not path.exists():
            raise Unavailable(f"Missing {path}")
    metadata = dict(
        format=label,
        weights=str(weights),
        weight_bytes=weights.stat().st_size,
        drafter=str(drafter) if drafter and drafter.exists() else None,
        dit=str(required[-2]) if backend == "cpp" else str(config.dit),
        decoder=str(required[-1]) if backend == "cpp" else str(config.decoder),
        **metadata_extra,
    )
    for name in ("target", "dit", "decoder"):
        path = getattr(config, name) / "config.json"
        if path.is_file():
            metadata[f"{name}_config_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if backend == "pytorch" and config.lm_backend == "vllm":
        # A C++ language model has no KV-cache budget to report.
        metadata.update(kv_cache_bytes=config.kv_cache_memory_bytes, gpu_utilization=config.gpu_memory_utilization)
    if backend == "cpp":
        metadata["executables"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in programs}
    settings = {**os.environ, **env}
    names = (
        "ACEMUSIC_LOW_VRAM",
        "ACEMUSIC_AUDIO_VRAM_GIB",
        "ACEMUSIC_DECODER_HALF",
        "ACEMUSIC_ENCODER_BITS",
        "ACEMUSIC_SPLIT_VOCAB",
        "ACEMUSIC_NANOVLLM_EAGER",
        "ACEMUSIC_NANOVLLM_DECODE_ATTN",
        "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL",
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
    )
    metadata["environment"] = {k: settings[k] for k in names if k in settings}
    return config, env, metadata
