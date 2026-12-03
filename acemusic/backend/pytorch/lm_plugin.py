"""Register the Flash architecture in the frontend and in vLLM's spawned workers."""

import os
from pathlib import Path
import sys

PACKAGE = __package__
AMD_ARCHITECTURE = "AceAmdFlashLoop"
NATIVE_ARCHITECTURE = "AceNativeFlashLoop2"


def register():
    """vLLM general plugin entry point. Model classes are imported on demand."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(AMD_ARCHITECTURE, f"{PACKAGE}.lm_loop_rocm:AceAmdFlashLoop2")
    ModelRegistry.register_model(NATIVE_ARCHITECTURE, f"{PACKAGE}.lm_loop_native:AceNativeFlashLoop2")


def enable_plugin():
    """Make the packaged entry point visible to vLLM, including subprocesses."""
    plugins = str(Path(__file__).with_name("vllm_plugins"))
    if plugins not in sys.path:
        sys.path.insert(0, plugins)
    paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if plugins not in paths:
        os.environ["PYTHONPATH"] = os.pathsep.join([plugins, *filter(None, paths)])
    if "VLLM_PLUGINS" in os.environ:
        allowed = os.environ["VLLM_PLUGINS"].split(",")
        if "acemusic_loop" not in allowed:
            os.environ["VLLM_PLUGINS"] = ",".join([*filter(None, allowed), "acemusic_loop"])
