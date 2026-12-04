"""GPU-free: the release shims of vLLM 0.22 and 0.23 against the installed release."""

import contextlib
import inspect
from types import SimpleNamespace as NS

import pytest
import torch
import vllm

from veer import vllm_adapter
from veer.vllm_adapter import kv


pytestmark = pytest.mark.skipif(vllm.__version__ not in ("0.22.1", "0.23.0"), reason="needs vLLM 0.22.1 or 0.23.0")


def test_import_and_patch_surface():
    cuda_before = torch.cuda.is_initialized()
    shim = vllm_adapter.load_shim()
    family = ".".join(vllm.__version__.split(".")[:2])
    assert vllm_adapter.KV_LAYOUT[family] == "per-layer"
    assert kv.kv_dims() == ("K B N H D" if family == "0.22" else "B K N H D")
    shim.apply()
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.core.sched.scheduler import Scheduler

    for name in (
        "veer_freeze",
        "veer_yield",
        "veer_unfreeze",
        "veer_inject",
        "veer_unpin",
        "veer_pin_all",
        "veer_unpin_all",
        "veer_reset_adoption",
    ):
        assert callable(getattr(EngineCore, name))
    assert Scheduler.add_request.__name__ == "_veer_add_request"
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod, Fp8MoEMethod, make_fp8_moe_kernel
    from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    assert callable(RoutedExperts._expert_routing_tables)
    assert "routing_tables" in inspect.signature(make_fp8_moe_kernel).parameters
    assert all(
        callable(x)
        for x in (
            Fp8LinearMethod,
            Fp8MoEMethod,
            BaseKVCacheMethod,
            UnquantizedLinearMethod,
            UnquantizedEmbeddingMethod,
            process_weights_after_loading,
        )
    )
    vllm_adapter.register()
    from veer.vllm_adapter.worker import VeerWorker

    assert callable(VeerWorker.initialize_from_config)
    assert cuda_before or not torch.cuda.is_initialized()


def test_cpu_scalars_meta_and_freeze():
    cuda_before = torch.cuda.is_initialized()
    shim = vllm_adapter.load_shim()
    defaults = shim.attention_defaults()
    assert {"_q_scale", "_k_scale", "_v_scale", "_prob_scale", "q_range", "k_range", "v_range"} <= defaults.keys()
    assert all(t.device.type == "cpu" for t in defaults.values())
    with shim.meta_build("cpu"):
        model = torch.nn.Linear(3, 4)
    assert model.weight.device.type == "meta"
    shim.rebuild_layer_state(torch.nn.Linear(2, 2), NS(quantization=None, dtype=torch.bfloat16), "cpu")
    pauses = []
    req = NS(
        request_id="p0#0-12345678",
        prompt_token_ids=[1, 2],
        output_token_ids=[3],
        num_computed_tokens=2,
        num_output_placeholders=1,
        is_finished=lambda: False,
    )
    scheduler = NS(
        set_pause_state=pauses.append,
        requests={req.request_id: req},
        kv_cache_manager=NS(get_block_ids=lambda _: ([2],)),
    )
    core = NS(scheduler=scheduler, batch_queue=[], model_executor=NS(collective_rpc=lambda _: None))
    assert shim.veer_freeze(core) is None
    req.num_output_placeholders = 0
    assert shim.veer_freeze(core) == [dict(id="p0#0", prompt=[1, 2], output=[3], computed=2, blocks=[2], more=[])]
    shim.veer_unfreeze(core)
    assert pauses[-1].name == "UNPAUSED"
    assert cuda_before or not torch.cuda.is_initialized()


def test_real_block_pool_adoption():
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.utils.hashing import get_hash_fn_by_name

    shim = vllm_adapter.load_shim()
    init_none_hash(get_hash_fn_by_name("sha256"))
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=2)
    core = NS(
        scheduler=NS(kv_cache_manager=NS(block_pool=pool)),
        vllm_config=NS(cache_config=NS(block_size=2, prefix_caching_hash_algo="sha256")),
    )
    shim.veer_pin_all(core)
    targets = [b.block_id for b in core._veer_all]
    rec = dict(id="p0#0", prompt=[1, 2, 3], output=[], computed=3, blocks=targets[:2], more=[])
    result = shim.veer_inject(core, [rec], unpin_all=True)
    assert result["hashed_blocks"] == 1 and result["direct"] == 1
    groups, computed = core.scheduler._veer_adopt["p0#1"]
    assert computed == 3 and [b.block_id for b in groups[0]] == targets[:2]
    assert all(b.ref_cnt == 1 for b in groups[0])
    assert groups[0][0].block_hash is not None and groups[0][1].block_hash is None


def test_capture_adapter_gives_warmup_and_capture_their_own_turns(monkeypatch):
    cuda_before = torch.cuda.is_initialized()
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    import vllm.v1.worker.gpu_worker as gw

    shim = vllm_adapter.load_shim()
    events = []

    @contextlib.contextmanager
    def turn(what):
        events.append(("enter", what))
        try:
            yield
        finally:
            events.append(("exit", what))

    descs = [NS(cg_mode=NS(name="FULL"), num_tokens=n) for n in (16, 8)]
    old = vllm.__version__.startswith("0.22.")

    def capture(self, factory):
        for desc in descs:
            for warmup in (True, False):
                factory(desc) if old else factory(desc, warmup=warmup)
                events.append(("run", desc.num_tokens))

    monkeypatch.setattr(CudaGraphManager, "capture", capture)
    monkeypatch.setattr(gw, "kernel_warmup", lambda worker: None)
    monkeypatch.setattr(gw, "warmup_kernels", lambda: None)
    runner = NS(_dummy_run=lambda: None, profile_run=lambda: None)
    shim.gate_startup(runner, turn)
    CudaGraphManager.capture(None, lambda *a, **k: None)
    if old:  # 0.22: one call per descriptor, one turn
        assert events == [("enter", "graph FULL 16"), ("run", 16), ("run", 16), ("exit", "graph FULL 16"),
                          ("enter", "graph FULL 8"), ("run", 8), ("run", 8), ("exit", "graph FULL 8")]
    else:  # F4: the warm-up run and the capture each in their own turn
        assert events == [
            ("enter", "graph FULL 16 warmup"),
            ("run", 16),
            ("exit", "graph FULL 16 warmup"),
            ("enter", "graph FULL 16 capture"),
            ("run", 16),
            ("exit", "graph FULL 16 capture"),
            ("enter", "graph FULL 8 warmup"),
            ("run", 8),
            ("exit", "graph FULL 8 warmup"),
            ("enter", "graph FULL 8 capture"),
            ("run", 8),
            ("exit", "graph FULL 8 capture"),
        ]
    runner.profile_run()
    runner._dummy_run()
    worker = NS(vllm_config=NS(kernel_config=NS(enable_jit_warmup=False)), model_runner=runner, use_v2_model_runner=False)
    gw.kernel_warmup(worker)
    gw.warmup_kernels()
    assert cuda_before or not torch.cuda.is_initialized()

