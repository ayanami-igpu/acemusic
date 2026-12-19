"""Hardware compatibility: GPUs without native bfloat16 (Turing, e.g. the Colab T4)."""

import os

import torch


def needs_half() -> bool:
    """True on a CUDA GPU older than Ampere (compute capability < 8.0), where bf16 is not native.

    ``ACEMUSIC_HALF=1`` forces float16 and ``ACEMUSIC_HALF=0`` keeps bfloat16.
    """
    forced = os.environ.get("ACEMUSIC_HALF")
    if forced in ("0", "1"):
        return forced == "1"
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8


def default_dtype() -> str:
    """Name of the language model dtype for this machine."""
    return "float16" if needs_half() else "bfloat16"


def to_half(module):
    """Cast the bfloat16 parameters of a module to float16, leaving buffers (rotary tables) alone."""
    for parameter in module.parameters():
        if parameter.dtype == torch.bfloat16:
            parameter.data = parameter.data.to(torch.float16)
    return module
