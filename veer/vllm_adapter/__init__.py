"""vLLM plugin entry point (`vllm.general_plugins`), run in every vLLM process.

Applies the shim for the installed vLLM release family and registers the "veer" model loader.
An unsupported release fails loudly rather than running without the patches.
"""

import importlib
import os
import sys

# release family -> module in shims/; every family listed was verified in source
SHIMS = {"0.22": "v0_22", "0.23": "v0_30", "0.25": "v0_30", "0.26": "v0_30", "0.27": "v0_30", "0.28": "v0_30", "0.29": "v0_30", "0.30": "v0_30", "0.31": "v0_30"}
# How each release family allocates KV: one buffer for all layers, or one per layer.
KV_LAYOUT = {"0.22": "per-layer", "0.23": "per-layer", "0.25": "per-layer", "0.26": "per-layer", "0.27": "per-layer",
             "0.28": "per-layer", "0.29": "one-buffer", "0.30": "one-buffer", "0.31": "one-buffer"}
shim = None  # this release family's shim module, set by register()


def load_shim():
    """This release family's shim module (also for processes that are not vLLM processes: the preflight)."""
    import vllm

    family = ".".join(vllm.__version__.split(".")[:2])
    assert family in SHIMS, f"no Veer shim for vLLM {vllm.__version__} (have {sorted(SHIMS)})"
    global shim
    shim = importlib.import_module(f"veer.vllm_adapter.shims.{SHIMS[family]}")
    return shim


def register() -> None:
    import vllm

    load_shim().apply()
    from veer.vllm_adapter import loader  # noqa: F401  (registers load_format "veer")

    # print, not logging: v0.31 configures vLLM's loggers from the engine config, i.e. after plugins load,
    # so an early log record is dropped.
    print(f"veer plugin registered: vllm {vllm.__version__}, shim {shim.__name__.rpartition(".")[2]}, pid {os.getpid()}",
          file=sys.stderr, flush=True)
