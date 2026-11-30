"""GPU-free: the attaching release's CUDA-graph capture in turns (shim.gate_startup, F4 of the SLO handoff): a batch
descriptor's warm-up run and its capture get a turn each, switched only outside torch.cuda.graph. vLLM 0.28-0.31:
.venvs/vllm-<ver>/bin/python -m pytest tests/test_startup_capture_turns.py"""

import contextlib
import os
from types import SimpleNamespace as NS

import pytest
import torch

if not torch.cuda.is_available():  # before vLLM loads its Triton kernels, as the kernel tests do
    os.environ.setdefault("TRITON_INTERPRET", "1")

import vllm

from veer import vllm_adapter

pytestmark = pytest.mark.skipif(not vllm.__version__.startswith(("0.28.", "0.29.", "0.30.", "0.31.")), reason="the v0_30 shim's capture")


def test_capture_adapter_gives_warmup_and_capture_their_own_turns(monkeypatch):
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

    def capture(self, factory):
        for desc in descs:
            for warmup in (True, False):
                factory(desc, warmup=warmup)
                events.append(("run", desc.num_tokens))

    monkeypatch.setattr(CudaGraphManager, "capture", capture)
    monkeypatch.setattr(gw, "kernel_warmup", lambda: None)
    monkeypatch.setattr(gw, "warmup_kernels", lambda: None)
    runner = NS(_dummy_run=lambda: None, profile_run=lambda: None)
    shim.gate_startup(runner, turn)
    CudaGraphManager.capture(None, lambda *a, **k: None)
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


def test_piecewise_capture_starts_its_own_turn_before_the_capture_call(monkeypatch):
    """Non-breakable PIECEWISE: one create_forward_fn call; the turn changes just before forward_fn(PIECEWISE), outside
    the graph, never inside the call (F4)."""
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

    def capture(self, factory):  # vLLM's loop for a non-breakable PIECEWISE descriptor
        desc = NS(cg_mode=NS(name="PIECEWISE"), num_tokens=32)
        fn = factory(desc, warmup=True)
        fn(NS(name="NONE"))
        fn(NS(name="PIECEWISE"))

    monkeypatch.setattr(CudaGraphManager, "capture", capture)
    monkeypatch.setattr(gw, "kernel_warmup", lambda: None)
    monkeypatch.setattr(gw, "warmup_kernels", lambda: None)
    shim.gate_startup(NS(_dummy_run=lambda: None, profile_run=lambda: None), turn)
    CudaGraphManager.capture(None, lambda desc, warmup: lambda mode: events.append(("forward", mode.name)))
    assert events == [("enter", "graph PIECEWISE 32 warmup"), ("forward", "NONE"), ("exit", "graph PIECEWISE 32 warmup"),
                      ("enter", "graph PIECEWISE 32 capture"), ("forward", "PIECEWISE"), ("exit", "graph PIECEWISE 32 capture")]


def test_kernel_warmup_steps_cover_both_releases():
    """F5's guard: every global the real kernel_warmup references is a known step or host-side, so it splits."""
    import vllm.model_executor.warmup.kernel_warmup as kw
    shim = vllm_adapter.load_shim()
    assert set(kw.kernel_warmup.__code__.co_names) <= shim.KERNEL_WARMUP_STEPS | shim.KERNEL_WARMUP_HOST


def test_kernel_warmup_runs_each_step_in_its_own_turn(monkeypatch):
    """F5: kernel_warmup outside a turn, each GPU step in one; the module's functions are restored afterwards."""
    import vllm.model_executor.warmup.kernel_warmup as kw
    import vllm.v1.worker.gpu_worker as gw
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    shim = vllm_adapter.load_shim()
    events = []

    @contextlib.contextmanager
    def turn(what):
        events.append(("enter", what))
        try:
            yield
        finally:
            events.append(("exit", what))

    ns = {}  # a kernel_warmup whose globals are vLLM's module, as the real one's are
    exec("def fake(worker):\n    _warmup_ll_bf16_router_gemm(None)\n    deep_gemm_warmup(None, 8)\n", kw.__dict__, ns)
    router, gemm = (lambda *a: events.append(("run", "router"))), (lambda *a: events.append(("run", "gemm")))
    monkeypatch.setattr(kw, "_warmup_ll_bf16_router_gemm", router)
    monkeypatch.setattr(kw, "deep_gemm_warmup", gemm)
    monkeypatch.setattr(gw, "kernel_warmup", ns["fake"])
    monkeypatch.setattr(gw, "warmup_kernels", lambda: None)
    monkeypatch.setattr(CudaGraphManager, "capture", CudaGraphManager.capture)
    shim.gate_startup(NS(_dummy_run=lambda: None, profile_run=lambda: None), turn)
    worker = NS(vllm_config=NS(kernel_config=NS(enable_jit_warmup=False)), model_runner=NS(), use_v2_model_runner=True)
    gw.kernel_warmup(worker)
    assert events == [("enter", "kernel_warmup _warmup_ll_bf16_router_gemm"), ("run", "router"),
                      ("exit", "kernel_warmup _warmup_ll_bf16_router_gemm"),
                      ("enter", "kernel_warmup deep_gemm_warmup"), ("run", "gemm"), ("exit", "kernel_warmup deep_gemm_warmup")]
    assert kw._warmup_ll_bf16_router_gemm is router and kw.deep_gemm_warmup is gemm
