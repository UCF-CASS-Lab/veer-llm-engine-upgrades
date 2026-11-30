"""What one vLLM release would put on the GPU for a model, without a GPU allocation or a keeper.

    .venvs/vllm-<ver>/bin/python scripts/release_fingerprint.py assets/Qwen3-4B fingerprint.json

Builds the release's model on the meta device, as the preflight does, and writes one JSON object: every
weight tensor (name -> shape, dtype, kind), what the KV bytes depend on (block size, attention backend,
KV dtype, layout, how the pool is allocated), and whether the vLLM internals the shim
names exist. `bench.compat` compares these between consecutive releases. Plugins are off, so this also runs
in releases the shim does not cover.
"""

import importlib
import json
import os
import socket
import sys
from pathlib import Path

os.environ["VLLM_PLUGINS"] = "none"  # no plugin has this name: the veer plugin asserts on unknown releases

import contextlib  # noqa: E402

import torch  # noqa: E402

# No GPU is touched: where a release asks the device for its compute capability (to pick an attention backend),
# it gets this machine's answer (Blackwell, 12.0) as a constant, the same for every release.
# FP_CAPABILITY=9,0 fingerprints for another GPU generation (a model whose kernels exist only there).
CAP = tuple(int(x) for x in os.environ.get("FP_CAPABILITY", "12,0").split(","))
torch.cuda.get_device_capability = lambda *a, **k: CAP

import vllm  # noqa: E402

try:  # releases before 0.11 map the device through NVML first, and refuse when no GPU is visible
    from vllm.platforms import current_platform
    from vllm.platforms.interface import DeviceCapability

    type(current_platform).get_device_capability = classmethod(lambda cls, device_id=0: DeviceCapability(major=CAP[0], minor=CAP[1]))
except ImportError:
    pass
from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment  # noqa: E402
from vllm.engine.arg_utils import AsyncEngineArgs  # noqa: E402

from veer.vllm_adapter import kv  # noqa: E402

try:  # 0.6.5+
    from vllm.config import set_current_vllm_config
except ImportError:
    set_current_vllm_config = lambda config: contextlib.nullcontext()
try:  # 0.11+
    from vllm.utils.torch_utils import set_default_torch_dtype
except ImportError:
    from vllm.model_executor.model_loader.utils import set_default_torch_dtype


def build(config):
    """The release's model object for `config`, built by the release's own loader code."""
    try:  # 0.9+
        from vllm.model_executor.model_loader.utils import initialize_model

        return initialize_model(vllm_config=config, model_config=config.model_config)
    except ImportError:
        from vllm.model_executor.model_loader.loader import _initialize_model
    try:  # 0.6.5-0.8
        return _initialize_model(vllm_config=config)
    except TypeError:  # 0.6.3, 0.6.4
        return _initialize_model(config.model_config, config.load_config, config.lora_config, config.cache_config,
                                 config.scheduler_config)


def kv_facts(model, config) -> dict:
    """What the KV bytes depend on, read the same way in every release: the attention backend and KV dtype of
    the attention layers, the block size, the resolved layout where a release has one, how the pool is
    allocated, and the engine a release runs by default (before 0.8: the old v0 engine, whose cache manager
    and KV tensors are a different design)."""
    cache = config.cache_config
    attn = [m for m in model.modules() if hasattr(m, "kv_cache_dtype")]

    def backend(m) -> str:
        if hasattr(m, "attn_backend"):  # 0.11+
            name = m.attn_backend.get_name()
        elif hasattr(m, "backend"):  # an enum member
            name = getattr(m.backend, "name", str(m.backend))
        else:
            name = type(getattr(m, "impl", m)).__name__
        # one name per backend across eras: the v1 engine's backends and the old impl classes were renamed, not changed
        return str(name).upper().removesuffix("_VLLM_V1").removesuffix("IMPL").replace("FLASHATTENTION", "FLASH_ATTN")

    if hasattr(cache, "get_resolved_kv_cache_layout"):  # 0.30+; resolved only inside an engine core
        try:
            layout = str(cache.get_resolved_kv_cache_layout())
        except ValueError:
            layout = "unresolved"
    else:
        try:  # 0.25-0.29
            from vllm.v1.attention.backends.utils import get_kv_cache_layout

            layout = str(get_kv_cache_layout())
        except Exception:
            layout = "unresolved"
    import vllm.envs as envs

    # read, not imported: in some releases importing the worker package needs a GPU driver (triton)
    worker_utils = Path(vllm.__file__).parent / "v1/worker/utils.py"
    one_buffer = worker_utils.exists() and "def allocate_kv_cache" in worker_utils.read_text()
    v0 = not (Path(vllm.__file__).parent / "v1/engine/core.py").exists() or not getattr(envs, "VLLM_USE_V1", True)
    return {"block_size": cache.block_size, "backends": sorted({backend(m) for m in attn}),
            "kv_dtypes": sorted({str(m.kv_cache_dtype) for m in attn}), "layout": layout, "engine": "v0" if v0 else "v1",
            # 0.29+: one zero-filled buffer for all layers (worker/utils.py); before: one tensor per layer
            "allocation": "one-buffer" if one_buffer else "per-layer"}


# Private names the shim and the worker use (veer/vllm_adapter/shims/v0_30.py, worker.py): module, attribute path.
INTERNALS = [("vllm.v1.core.sched.interface", "PauseState.PAUSED_ALL"),
             ("vllm.v1.core.sched.scheduler", "Scheduler.set_pause_state"),
             ("vllm.v1.core.sched.scheduler", "Scheduler.add_request"),
             ("vllm.v1.engine.core", "EngineCore"),
             ("vllm.v1.core.kv_cache_utils", "hash_block_tokens"),
             ("vllm.utils.hashing", "get_hash_fn_by_name"),
             ("vllm.v1.core.block_pool", "BlockPool.touch"),
             ("vllm.v1.core.block_pool", "BlockPool.cache_full_blocks"),
             ("vllm.v1.core.block_pool", "BlockPool.free_blocks"),
             ("vllm.v1.core.block_pool", "BlockPool.evict_blocks"),
             ("vllm.v1.core.kv_cache_manager", "KVCacheManager.get_block_ids"),
             ("vllm.v1.worker.gpu_worker", "Worker._maybe_get_memory_pool_context"),
             ("vllm.model_executor.model_loader", "register_model_loader"),
             ("vllm.v1.engine.async_llm", "AsyncLLM.collective_rpc")]


def _present(module: str, path: str) -> bool:
    try:
        obj = importlib.import_module(module)
    except ImportError:
        return False
    except Exception:  # the module exists but cannot be imported without a GPU (old releases, triton)
        return None
    for part in path.split("."):
        if not hasattr(obj, part):
            return False
        obj = getattr(obj, part)
    return True


def main(model_path: str) -> dict:
    config = AsyncEngineArgs(model=model_path).create_engine_config()
    with set_current_vllm_config(config):  # model construction asks for the process groups (CPU, gloo)
        for attempt in range(5):  # a free port can be taken between asking for it and using it (parallel runs)
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            try:
                init_distributed_environment(1, 0, f"tcp://127.0.0.1:{port}", 0, backend="gloo")
                break
            except RuntimeError:
                if attempt == 4:
                    raise
        ensure_model_parallel_initialized(1, 1)
    dtype = config.model_config.dtype
    dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    with set_current_vllm_config(config), set_default_torch_dtype(dtype), torch.device("meta"):
        model = build(config)
        facts = kv_facts(model, config)
    weights = {}
    for device in ("meta", "cpu"):
        for name, (t, kind) in kv.model_tensors(model, device).items():
            weights[name] = [list(t.shape), str(t.dtype).removeprefix("torch."), kind + ("" if device == "meta" else "-cpu")]
    return {"vllm": vllm.__version__, "torch": torch.__version__, "model": model_path,
            "weights": dict(sorted(weights.items())),
            "modules": sorted(dict(model.named_modules(remove_duplicate=False))),
            "kv": facts,
            "internals": {f"{m}:{p}": _present(m, p) for m, p in INTERNALS}}


if __name__ == "__main__":
    out = json.dumps(main(sys.argv[1]), indent=1)  # vLLM logs to stdout, so the result goes to a file
    open(sys.argv[2], "w").write(out)
