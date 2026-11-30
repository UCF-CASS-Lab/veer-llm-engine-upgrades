"""GPU-free: the new release's start-up GPU turns around vLLM's compile phase."""

import ast
import asyncio
import builtins
import contextlib
import gc
import importlib
import importlib.util
import inspect
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

interpreted = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason='kernels run on CPU tensors: CUDA_VISIBLE_DEVICES= python -m pytest tests -m "not gpu"',
)

from veer import vllm_adapter
from veer.router import Router
from veer.upgrade import Gate


class FakeGate:
    def __init__(self):
        self.held = False
        self.events = []

    def __call__(self, op, what):
        assert op == "done" or self.held == (op == "yield")
        if op in ("done", "yield") and self.held:
            assert self.events[-1] == ("sync", None)
        self.held = op in ("want", "resume")
        self.events.append((op, what))

    def sync(self):
        assert self.held
        self.events.append(("sync", None))

    @property
    def ops(self):
        return [{"yield": "done", "resume": "want"}.get(op, op) for op, _ in self.events if op != "sync"]


@pytest.fixture
def startup(monkeypatch):
    cuda_before = torch.cuda.is_initialized()
    from torch._dynamo.callback import CallbackArgs, CallbackTrigger, callback_handler
    import vllm.v1.worker

    gw = ModuleType("vllm.v1.worker.gpu_worker")
    gw.Worker = object
    gw.kernel_warmup = gw.warmup_kernels = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, gw.__name__, gw)
    monkeypatch.setattr(vllm.v1.worker, "gpu_worker", gw, raising=False)
    graphs = ModuleType("vllm.v1.worker.gpu.cudagraph_utils")
    graphs.CudaGraphManager = type("CudaGraphManager", (), {"capture": lambda *a, **kw: None})
    monkeypatch.setitem(sys.modules, graphs.__name__, graphs)
    path = Path(__file__).resolve().parents[1] / "veer/vllm_adapter/worker.py"
    spec = importlib.util.spec_from_file_location("startup_worker", path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    gate = FakeGate()
    wire_gate = worker._gate
    monkeypatch.setattr(worker, "GATE", "fake://startup")
    monkeypatch.setattr(worker, "_gate", gate)
    monkeypatch.setattr(torch.cuda, "synchronize", gate.sync)
    monkeypatch.setattr(vllm_adapter, "shim", None)
    shim = vllm_adapter.load_shim()
    callbacks = (list(callback_handler.start_callbacks), list(callback_handler.end_callbacks))

    def profile(body):
        runner = NS(profile_run=body, _dummy_run=lambda: None, _dummy_sampler_run=lambda: None)
        shim.gate_startup(runner, worker.turn)
        return runner.profile_run

    yield NS(
        worker=worker,
        gate=gate,
        wire_gate=wire_gate,
        profile=profile,
        handler=callback_handler,
        args=lambda trigger="DYNAMO": CallbackArgs(CallbackTrigger[trigger], "dynamo"),
    )
    assert not worker._in_turn
    assert callback_handler.start_callbacks == callbacks[0]
    assert callback_handler.end_callbacks == callbacks[1]
    assert cuda_before or not torch.cuda.is_initialized()


def test_profile_compile_returns_turn(startup):
    args = startup.args()

    def profile_run():
        assert startup.gate.held
        startup.handler.run_start_callbacks(args)
        try:
            assert not startup.gate.held, "cold compilation holds the GPU turn"
        finally:
            startup.handler.run_end_callbacks(args)
        assert startup.gate.held

    startup.profile(profile_run)()
    assert startup.gate.ops == ["want", "done", "want", "done"]
    assert {what for op, what in startup.gate.events if op != "sync"} == {"profile_run"}


@contextlib.contextmanager
def compiling(startup, trigger="DYNAMO"):
    args = startup.args(trigger)
    startup.handler.run_start_callbacks(args)
    try:
        yield
    finally:
        startup.handler.run_end_callbacks(args)


def test_nested_compiles_and_turns(startup):
    def profile_run():
        with startup.worker.turn("dummy_run"):
            with compiling(startup):
                with startup.worker.turn("nested while compiling"), compiling(startup):
                    assert not startup.gate.held
                assert not startup.gate.held
                assert startup.gate.ops == ["want", "done"]
            assert startup.gate.held

    startup.profile(profile_run)()
    assert startup.gate.ops == ["want", "done", "want", "done"]


def test_several_frames_and_repeated_profiles(startup):
    def profile_run():
        for _ in range(3):
            with compiling(startup):
                assert not startup.gate.held
            assert startup.gate.held

    profile = startup.profile(profile_run)
    profile()
    profile()
    assert startup.gate.ops == ["want", "done"] * 8


def test_no_compile_keeps_one_turn(startup):
    def profile_run():
        with startup.worker.turn("dummy_run"):
            assert startup.gate.held

    startup.profile(profile_run)()
    assert startup.gate.ops == ["want", "done"]


@pytest.mark.parametrize("where", ["body", "compile", "unpaired_start"])
def test_exception_releases_only_held_turn_and_removes_callbacks(startup, where):
    def profile_run():
        if where == "unpaired_start":
            startup.handler.run_start_callbacks(startup.args())
            raise ValueError("compile failed")
        with compiling(startup) if where == "compile" else contextlib.nullcontext():
            raise ValueError("compile failed")

    with pytest.raises(ValueError, match="compile failed"):
        startup.profile(profile_run)()
    assert startup.gate.ops == (
        ["want", "done"] * (2 if where == "compile" else 1) + (["done"] if where == "unpaired_start" else [])
    )
    assert not startup.gate.held
    with compiling(startup):
        pass
    startup.profile(lambda: None)()
    assert startup.gate.ops[-2:] == ["want", "done"]


@pytest.mark.parametrize("trigger", ["LAZY_BACKWARD", "TRITON_AUTOTUNING", "CUDAGRAPH_RECORDING"])
def test_gpu_callback_triggers_keep_turn(startup, trigger):
    def profile_run():
        with compiling(startup, trigger):
            assert startup.gate.held
        assert startup.gate.ops == ["want"]

    startup.profile(profile_run)()
    assert startup.gate.ops == ["want", "done"]


def test_unrelated_thread_does_not_release_turn(startup):
    def elsewhere():
        with compiling(startup):
            pass

    def profile_run():
        thread = threading.Thread(target=elsewhere)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert startup.gate.held
        assert startup.gate.ops == ["want"]

    startup.profile(profile_run)()
    assert startup.gate.ops == ["want", "done"]


def test_callbacks_without_arguments(startup):
    def profile_run():
        for callback in list(startup.handler.start_callbacks):
            callback()
        assert not startup.gate.held
        for callback in list(startup.handler.end_callbacks):
            callback()
        assert startup.gate.held

    startup.profile(profile_run)()
    assert startup.gate.ops == ["want", "done", "want", "done"]


@pytest.mark.parametrize(
    "missing",
    ["module", "register_start_callback", "register_end_callback", "remove_start_callback", "remove_end_callback"],
)
def test_missing_callback_api_keeps_original_turn(startup, monkeypatch, missing):
    if missing == "module":
        original_import = builtins.__import__

        def without_callbacks(name, *args, **kwargs):
            if name == "torch._dynamo.callback":
                raise ImportError("no compile callbacks")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", without_callbacks)
    else:
        monkeypatch.setattr(startup.handler, missing, None)

    def profile_run():
        with compiling(startup):
            assert startup.gate.held

    startup.profile(profile_run)()
    assert startup.gate.ops == ["want", "done"]


def test_callbacks_are_scoped_to_startup_turns(startup, monkeypatch):
    with compiling(startup):
        assert not startup.gate.held
    profile = startup.profile(lambda: None)
    profile()
    assert startup.gate.ops == ["want", "done"]
    monkeypatch.setattr(startup.worker, "GATE", None)

    def unexpected():
        pytest.fail("serving should not look up compilation callbacks")

    monkeypatch.setattr(startup.worker, "_compile_callback_handler", unexpected)
    profile()
    with compiling(startup):
        assert not startup.gate.held
    assert startup.gate.ops == ["want", "done"]


def test_real_cold_cpu_torch_compile_and_cache_hit(startup):
    torch._dynamo.reset()
    compiled = []

    def backend(graph, inputs):
        assert not startup.gate.held, "real Dynamo backend holds the GPU turn"
        compiled.append(graph)

        def execute(*args):
            assert startup.gate.held, "compiled frame ran before the turn was reacquired"
            return graph.forward(*args)

        return execute

    fn = torch.compile(lambda x: x + 1, backend=backend, fullgraph=True)
    x = torch.ones(2)
    profile = startup.profile(lambda: fn(x))
    try:
        assert torch.equal(profile(), x + 1)
        assert len(compiled) == 1
        assert startup.gate.ops == ["want", "done", "want", "done"]
        startup.gate.events.clear()
        assert torch.equal(profile(), x + 1)
        assert len(compiled) == 1
        assert startup.gate.ops == ["want", "done"]
    finally:
        torch._dynamo.reset()


def test_four_ranks_wait_for_last_compiler_before_resuming(startup, monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()
        old_serving, resume_last = threading.Event(), threading.Event()
        old_serving.set()
        ready = [threading.Event() for _ in range(3)]
        all_compiling = threading.Barrier(4, timeout=10)
        events, errors = [], []
        ranks = {}

        async def old_call(kind, method):
            if method == "veer_yield":
                old_serving.clear()
            else:
                assert method == "veer_unfreeze"
                old_serving.set()
            return True

        router = NS(waiting=lambda: False, unstarted=lambda: 0, turn_admit=asyncio.Event(), token_gaps=[], tpot=lambda *args: None, phase=lambda *a, **kw: events.append(("phase", kw)))
        gate = Gate(router, NS(call=old_call), 4, r_tpot=1e9, lease_s=30)

        def sync():
            rank = ranks[threading.get_ident()]
            assert not old_serving.is_set()
            events.append(("sync", rank))

        monkeypatch.setattr(torch.cuda, "synchronize", sync)

        def rank_main(rank):
            ranks[threading.get_ident()] = rank
            spec = importlib.util.spec_from_file_location(f"compile_rank_{rank}", startup.worker.__file__)
            worker = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(worker)
            worker.GATE = "fake://startup"
            from torch._dynamo.callback import CompilationCallbackHandler

            handler = CompilationCallbackHandler()
            worker._compile_callback_handler = lambda: handler
            worker.vllm_adapter = NS(shim=NS(compile_turn=lambda *a: contextlib.nullcontext()))
            wants = 0

            def call(op, what):
                nonlocal wants
                events.append((op, rank))
                if op in ("want", "resume"):
                    wants += 1
                    if wants == 2 and rank < 3:
                        ready[rank].set()
                coroutine = rank_request(gate, rank, op, what)
                asyncio.run_coroutine_threadsafe(coroutine, loop).result(timeout=10)

            worker._gate = call
            try:
                with worker.turn("profile_run"):
                    with compiling(NS(handler=handler, args=startup.args)):
                        all_compiling.wait()
                        assert old_serving.is_set()
                        if rank == 3:
                            assert resume_last.wait(timeout=10)
                    events.append(("execute", rank))
                    assert not old_serving.is_set()
            except BaseException as error:
                errors.append(error)

        async def until(predicate):
            while not predicate():
                await asyncio.sleep(0.001)

        threads = [threading.Thread(target=rank_main, args=(i,), daemon=True) for i in range(4)]
        for thread in threads:
            thread.start()
        try:
            await asyncio.wait_for(until(lambda: all(event.is_set() for event in ready)), 10)
            assert old_serving.is_set()
            assert not any(op == "execute" for op, _ in events)
        except TimeoutError as error:
            raise AssertionError((errors, events)) from error
        finally:
            resume_last.set()
            await asyncio.wait_for(until(lambda: all(not thread.is_alive() for thread in threads)), 15)
        assert all(not thread.is_alive() for thread in threads)
        assert not errors, errors
        assert old_serving.is_set()
        assert [rank for op, rank in events if op == "execute"]
        for rank in range(4):
            assert [op for op, who in events if who == rank and op in ("want", "yield", "resume", "done")] == [
                "want",
                "yield",
                "resume",
                "done",
            ]
        assert len([1 for op, _ in events if op == "phase"]) == 2

    asyncio.run(run())


def test_aot_compile_returns_turn(startup):
    import vllm

    if int(vllm.__version__.split(".")[1]) < 22:
        pytest.skip("vLLM AOT path starts at 0.22.1")
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper as Wrapper

    torch._dynamo.reset()
    seen = []

    def backend(graph, inputs):
        seen.append(startup.gate.held)
        return graph.forward

    with torch._dynamo.config.patch(enable_aot_compile=True):
        fn = torch.compile(lambda x: (x + 1).sin(), backend=backend, fullgraph=True)
    assert hasattr(fn, "aot_compile")

    def profile_run():
        try:
            Wrapper.aot_compile(NS(_compiled_callable=fn), torch.ones(2))
        except Exception:
            assert seen
        assert startup.gate.held, "AOT return/exception did not reacquire"

    try:
        startup.profile(profile_run)()
        assert seen == [False], "real AOT backend holds the GPU turn"
        assert startup.gate.ops == ["want", "done", "want", "done"]
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("last_trigger", ["DYNAMO", "CUDAGRAPH_RECORDING"])
def test_compile_end_on_another_thread(startup, last_trigger):
    from torch._dynamo.callback import CallbackTrigger

    inside, owner_done = threading.Event(), threading.Event()
    errors = []

    def other():
        try:
            with startup.handler.install_callbacks(CallbackTrigger[last_trigger], "other"):
                inside.set()
                assert owner_done.wait(5)
        except BaseException as error:
            errors.append(error)

    def profile_run():
        thread = threading.Thread(target=other)
        try:
            with startup.handler.install_callbacks(CallbackTrigger.DYNAMO, "owner"):
                thread.start()
                assert inside.wait(5)
                assert not startup.gate.held
        finally:
            owner_done.set()
            thread.join(5)
        assert not thread.is_alive()
        assert not errors
        assert startup.gate.held, "end callback on another thread lost the reacquire"

    startup.profile(profile_run)()
    assert startup.gate.ops == ["want", "done", "want", "done"]


@pytest.mark.parametrize("frames,collective", [((1, 0), True), ((2, 1), True), ((1, 0), False)])
def test_asymmetric_compile_with_real_gate_and_turn(startup, monkeypatch, frames, collective):
    from torch._dynamo.callback import CompilationCallbackHandler

    async def run():
        loop = asyncio.get_running_loop()
        old_serving = threading.Event()
        old_serving.set()
        expired, errors, completed = [], [], []
        cold_inside, warm_finished = threading.Event(), threading.Event()
        begin = threading.Barrier(2, timeout=3)
        allreduce = threading.Barrier(2, timeout=3)
        compilers = threading.Barrier(2, timeout=3)

        async def old_call(kind, method):
            if method == "veer_yield":
                old_serving.clear()
            else:
                old_serving.set()
            return True

        router = NS(waiting=lambda: False, unstarted=lambda: 0, turn_admit=asyncio.Event(), token_gaps=[], tpot=lambda *a: None, phase=lambda *a, **kw: None)
        gate = Gate(router, NS(call=old_call), 2, r_tpot=1e9, lease_s=10)
        gate._expire = lambda: expired.append(True)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

        def rank_main(rank):
            spec = importlib.util.spec_from_file_location(f"aot_rank_{rank}", startup.worker.__file__)
            worker = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(worker)
            handler = CompilationCallbackHandler()
            worker._compile_callback_handler = lambda: handler
            worker.GATE = "fake://startup"
            worker.vllm_adapter = NS(shim=NS(compile_turn=lambda *a: contextlib.nullcontext()))

            def call(op, what):
                coroutine = rank_request(gate, rank, op, what)
                asyncio.run_coroutine_threadsafe(coroutine, loop).result(timeout=3)

            worker._gate = call
            try:
                with worker.turn("profile_run"):
                    begin.wait()
                    for frame in range(max(frames)):
                        if frame < frames[rank]:
                            with compiling(NS(handler=handler, args=startup.args)):
                                if frames == (2, 1) and frame == 0:
                                    compilers.wait()
                                    assert old_serving.is_set()
                                if rank == 0:
                                    cold_inside.set()
                                    if not collective:
                                        assert warm_finished.wait(3)
                                        assert old_serving.is_set()
                        elif rank == 1:
                            assert cold_inside.wait(3)
                        if collective:
                            allreduce.wait()
                            assert not old_serving.is_set()
                            allreduce.wait()
                completed.append(rank)
            except BaseException as error:
                errors.append((rank, repr(error)))
            finally:
                if rank == 1:
                    warm_finished.set()

        threads = [threading.Thread(target=rank_main, args=(rank,), daemon=True) for rank in range(2)]
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            await asyncio.sleep(0.001)
        if gate.lease is not None:
            gate.lease.cancel()
        assert not expired, "asymmetric compilation waited for the lease"
        assert not errors, errors
        assert sorted(completed) == [0, 1]
        assert old_serving.is_set()

    asyncio.run(run())


@pytest.mark.parametrize("failure", [False, True])
def test_aot_scope_and_unrelated_jit(startup, failure):
    import vllm

    if int(vllm.__version__.split(".")[1]) < 22:
        pytest.skip("vLLM AOT path starts at 0.22.1")
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper as Wrapper

    original = Wrapper.aot_compile
    errors = []

    def unrelated():
        try:
            with compiling(startup):
                pass
        except BaseException as error:
            errors.append(error)

    def aot_compile(inputs):
        assert not startup.gate.held
        thread = threading.Thread(target=unrelated)
        thread.start()
        thread.join(5)
        assert not thread.is_alive()
        assert not errors
        assert not startup.gate.held, "unrelated JIT end consumed the AOT start"
        with compiling(startup):
            assert not startup.gate.held
        assert not startup.gate.held
        if failure:
            raise ValueError("AOT compile failed")
        return lambda: startup.gate.held

    def profile_run():
        holder = NS(_compiled_callable=NS(aot_compile=aot_compile))
        if failure:
            with pytest.raises(ValueError, match="AOT compile failed"):
                Wrapper.aot_compile(holder, torch.ones(2))
        else:
            artifact = Wrapper.aot_compile(holder, torch.ones(2))
            assert artifact(), "AOT artifact executed without a turn"
        assert startup.gate.held

    startup.profile(profile_run)()
    assert Wrapper.aot_compile is original
    assert startup.gate.ops == ["want", "done", "want", "done"]


async def rank_request(gate, rank, op, what):
    async def body():
        return dict(what=what, rank=rank)

    await Router.gate_call(NS(gate=gate), NS(json=body, match_info={"op": op}))


def test_gate_request_carries_process_identity(startup, monkeypatch):
    import json
    import os

    requests = []

    @contextlib.contextmanager
    def urlopen(request, timeout):
        assert timeout is None
        requests.append((request.full_url, json.loads(request.data)))
        yield NS(status=200)

    monkeypatch.setattr(startup.worker.urllib.request, "urlopen", urlopen)
    for op in ("want", "yield", "resume", "done"):
        startup.wire_gate(op, "profile_run")
    assert requests == [
        (f"fake://startup/gate/{op}", dict(what="profile_run", rank=os.getpid()))
        for op in ("want", "yield", "resume", "done")
    ]


def minor():
    import vllm

    return int(vllm.__version__.split(".")[1])


@pytest.mark.parametrize("failure", [False, True])
def test_warm_aot_cache_returns_turn(startup, monkeypatch, tmp_path, failure):
    if minor() < 22:
        pytest.skip("separate AOT cache loader introduced in 0.22")
    from vllm.compilation import decorators as d
    from vllm.config import CompilationMode

    cfg = NS(compilation_config=NS(mode=CompilationMode.NONE), compile_debug_dump_path=lambda: None)
    path = tmp_path / "model"
    path.touch()
    seen = []

    def cpu(phase):
        seen.append(phase)
        assert not startup.gate.held, f"{phase} held the GPU turn"

    def load(*a, **kw):
        cpu("Dynamo deserialization")
        if failure:
            raise ValueError("bad cached artifact")
        return artifact

    def forward(*a, **kw):
        assert startup.gate.held, "profiling forward ran without a turn"
        return "output"

    artifact = NS(
        source_info=lambda: {},
        disable_guard_check=lambda: cpu("guards"),
        _artifacts=NS(compiled_fn=NS(finalize_loading=lambda cfg: cpu("graph cache load"))),
    )
    monkeypatch.setattr(torch.compiler, "load_compiled_function", load)
    monkeypatch.setattr(d, "_verify_source_unchanged", lambda *a: cpu("source check"))
    monkeypatch.setattr(d, "set_current_vllm_config", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(d, "maybe_use_cudagraph_partition_wrapper", lambda *a: contextlib.nullcontext())
    monkeypatch.setenv("VLLM_FORCE_AOT_LOAD", "0")
    holder = NS(
        vllm_config=cfg,
        _is_encoder=False,
        forward=forward,
        compilation_config=NS(dynamic_shapes_config=NS(evaluate_guards=False)),
    )
    original = d.monitor_torch_compile

    def profile():
        loaded = d._try_load_aot_compiled_fn(holder, str(path))
        assert startup.gate.held
        assert loaded is (None if failure else artifact)
        if not failure:
            with d.monitor_profiling_run():
                forward()

    startup.profile(profile)()
    assert seen == (
        ["Dynamo deserialization"]
        if failure
        else ["Dynamo deserialization", "source check", "guards", "graph cache load"]
    )
    assert startup.gate.ops == ["want", "done", "want", "done"]
    assert d.monitor_torch_compile is original


@pytest.mark.parametrize("failure", [False, True])
def test_aot_compile_save_and_mixed_monitor(startup, monkeypatch, failure):
    if minor() < 22:
        pytest.skip("context monitor introduced in 0.22")
    from vllm.compilation import decorators as d
    from vllm.config import CompilationMode

    cfg = NS(compilation_config=NS(mode=CompilationMode.NONE), compile_debug_dump_path=lambda: None)

    def profile():
        try:
            with d.monitor_torch_compile(cfg):
                assert not startup.gate.held, "AOT compile/save held the turn"
                with startup.handler.install_callbacks(startup.args().callback_trigger, "compile"):
                    assert not startup.gate.held
                if failure:
                    raise ValueError("save failed")
        except ValueError:
            assert failure
        assert startup.gate.held
        with d.monitor_torch_compile(cfg, "compile and initial warmup %.2f s"):
            assert startup.gate.held

    startup.profile(profile)()
    assert startup.gate.ops == ["want", "done", "want", "done"]


@pytest.mark.parametrize("failure", [False, True])
def test_ll_bf16_compile_returns_turn(startup, monkeypatch, failure):
    if minor() < 26:
        pytest.skip("ll_bf16 router warmup introduced in 0.26")
    ll = importlib.import_module("vllm.model_executor.kernels.linear.cute_dsl.ll_bf16")
    gemm = ll.LLBf16Gemm()
    seen, launched = [], []

    def compile_key(key):
        seen.append(key.backend)
        assert not startup.gate.held, "CuTe fake-tensor compilation held the GPU turn"
        if failure:
            raise ValueError("CuTe compile failed")

        def launch(*args):
            assert startup.gate.held, "CuTe GPU launch escaped the turn"
            launched.append(key.backend)

        if key.backend == "splitk":
            gemm._splitk_cache[key.split_k, key.num_stages] = launch
        else:
            gemm._compiled_cache[key.M, key.K, key.bs] = launch

    monkeypatch.setattr(gemm, "_validate_inputs", lambda *a: None)
    monkeypatch.setattr(ll, "_stream", lambda: 0)
    monkeypatch.setattr(gemm, "_compile_dotprod", compile_key)
    monkeypatch.setattr(gemm, "_compile_splitk", compile_key)
    original = ll.LLBf16Gemm.warmup

    def profile():
        try:
            gemm.warmup(shapes=[(7168, 256)], m_values=[1, 16])
        except ValueError:
            assert failure
        assert startup.gate.held, "GPU work after CuTe warmup has no turn"
        if not failure:
            for m in (1, 16):
                gemm(torch.empty(m, 7168, dtype=torch.bfloat16), torch.empty(256, 7168, dtype=torch.bfloat16))

    startup.profile(profile)()
    assert seen == (["dotprod"] if failure else ["dotprod", "splitk"])
    assert startup.gate.ops == ["want", "done", "want", "done"]
    assert ll.LLBf16Gemm.warmup is original
    assert launched == ([] if failure else ["dotprod", "splitk"])


def test_graph_cache_returns_turn_in_every_release(startup):
    import inspect
    from vllm.compilation.backends import CompilerManager

    original = CompilerManager.compile
    seen = []

    def load(*args):
        seen.append("load")
        assert not startup.gate.held, "graph cache load holds the turn"
        return lambda: startup.gate.held

    holder = NS(load=load)
    args = dict(graph=None, example_inputs=[], additional_inductor_config={}, compilation_config=NS(compilation_time=0))
    if "compile_range" in inspect.signature(original).parameters:
        args["compile_range"] = NS(start=1, end=2048)

    def profile():
        runnable = CompilerManager.compile(holder, **args)
        assert runnable(), "compiled graph executed without the turn"

    startup.profile(profile)()
    assert seen == ["load"]
    assert startup.gate.ops == ["want", "done", "want", "done"]
    assert CompilerManager.compile is original


@pytest.mark.parametrize("failure", [False, True])
def test_early_aot_cache_and_compile(startup, monkeypatch, failure):
    if minor() not in (13, 14):
        pytest.skip("inline AOT loader in 0.13/0.14")
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper as Wrapper

    def cpu(*a, **kw):
        assert not startup.gate.held
        if failure:
            raise ValueError("compile or cache failure")
        return lambda: startup.gate.held

    monkeypatch.setattr(torch.compiler, "load_compiled_function", cpu)
    original = Wrapper.aot_compile

    def profile():
        for call in (
            lambda: Wrapper.aot_compile(NS(_compiled_callable=NS(aot_compile=cpu))),
            lambda: torch.compiler.load_compiled_function(None),
        ):
            if failure:
                with pytest.raises(ValueError, match="compile or cache failure"):
                    call()
            else:
                assert call()()
            assert startup.gate.held

    startup.profile(profile)()
    assert Wrapper.aot_compile is original
    assert startup.gate.ops == ["want", "done", "want", "done", "want", "done"]


@interpreted
def test_worker_prepare_never_launches_translation_or_zero(startup, monkeypatch):
    from test_kvxlate_layout import make_pool, addresses
    from veer.kvxlate import kernel
    from veer.vllm_adapter.verify import Verifier

    src, sb, _ = make_pool("BKNHD")
    dst, db, _ = make_pool("BLNHC")
    worker = startup.worker.VeerWorker()
    worker.xlate_src, worker.xlate_dst = src, dst
    worker.xlate_sb, worker.xlate_db = addresses(sb), addresses(db)
    calls = []
    monkeypatch.setattr(kernel.PreparedWave, "warmup", lambda wave: calls.append("translation"))
    monkeypatch.setattr(Verifier, "warmup", lambda verifier: calls.append("verify"))

    def zero(ranges, device, *, warmup=False):
        assert warmup, "worker preparation launched zeroing instead of compiling"
        calls.append("zero")

    monkeypatch.setattr(kernel, "zero_byte_ranges", zero)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (123, 456))
    saved = [x.clone() for x in sb + db]
    assert worker.veer_xlate_prepare([[0, 1], [2, 3]], verify=True)["ok"]
    assert calls == ["translation", "zero", "verify"]
    assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(saved, sb + db))


@pytest.mark.parametrize("failure", [False, True])
def test_early_aot_save_returns_turn(startup, tmp_path, failure):
    if minor() not in (13, 14):
        pytest.skip("inline AOT saving in 0.13/0.14")
    from torch._dynamo.aot_compile import AOTCompiledFunction

    def serialize(self):
        assert not startup.gate.held, "AOT serialization held the turn"
        if failure:
            raise ValueError("save failed")
        return b"compiled artifact"

    artifact = type("Artifact", (), {"serialize": serialize})()

    def profile():
        if failure:
            with pytest.raises(ValueError, match="save failed"):
                AOTCompiledFunction.save_compiled_function(artifact, tmp_path / "model")
        else:
            AOTCompiledFunction.save_compiled_function(artifact, tmp_path / "model")
        assert startup.gate.held

    startup.profile(profile)()
    assert startup.gate.ops == ["want", "done", "want", "done"]


def test_pause_launches_hit_precompiled_keys(tmp_path):
    code = r"""
import os
from dataclasses import replace
from types import SimpleNamespace as NS
import torch
import triton
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.runtime.driver import driver
import veer.kvxlate.kernel as k
from veer.vllm_adapter.verify import Verifier, _verify_slabs
from tests.test_kvxlate_layout import make_pool, addresses

os.environ['TRITON_INTERPRET'] = '1'
phase = 'prepare'
misses, launches, loaded, launchers = [], [], [], []

def load_binary(name, binary, shared, device):
    assert phase == 'prepare', f'in-pause module load: {name}'
    assert binary
    loaded.append(name)
    return object(), object(), 1, 0, 1024

def launcher_cls(src, metadata):
    assert phase == 'prepare', f'in-pause launcher build: {metadata.name}'
    launchers.append(metadata.name)
    def launch(*args):
        assert phase == 'pause', 'preparation launched a kernel'
        launches.append(src.fn.__name__)
    return launch
driver.set_active(NS(get_current_target=lambda: GPUTarget('cuda', 120, 32),
                     get_current_device=lambda: 0, get_current_stream=lambda device: 0,
                     launcher_cls=launcher_cls,
                     utils=NS(load_binary=load_binary,
                              get_device_properties=lambda device: {'max_shared_mem': 1 << 20})))

def cache_miss(**kw):
    name = kw['fn'].name
    assert phase == 'prepare', f'in-pause compilation: {name}'
    misses.append(name)

knobs.runtime.jit_cache_hook = cache_miss

prepared = []
for family, target in (('KBNHD', 'BKNHD'), ('BKNHD', 'BHNC')):
    src, sb, _ = make_pool(family)
    dst, db, _ = make_pool(target)
    ids = list(range(20))
    p = k.prepare_translation(src, addresses(sb), dst, addresses(db), ids, ids)
    before = [t.clone() for t in sb + db]
    k.warmup(p)
    verifier = Verifier(p)
    verifier.warmup()
    assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a,b in zip(before, sb+db))
    prepared.append((p, verifier))
k.zero_byte_ranges([(0, 1)], torch.device('cpu'), warmup=True)
assert not launches
for fn in (k._translate_slabs, k._zero_byte_ranges, _verify_slabs):
    binaries = list(fn.device_caches[0][0].values())
    assert binaries, fn.__name__
    for binary in binaries:
        assert binary.asm['ptx']
        assert binary.module is not None, f'{fn.__name__}: module not loaded before freeze'
        assert vars(binary).get('_run', vars(binary).get('run')) is not None, f'{fn.__name__}: launcher not built before freeze'
assert loaded and len(loaded) == len(launchers)
before_misses = list(misses)
keys = {id(fn): set(fn.device_caches[0][0]) for fn in (k._translate_slabs, k._zero_byte_ranges, _verify_slabs)}
phase = 'pause'
for p, verifier in prepared:
    for first, stop in ((0, 1), (1, 4), (2, 5), (0, 0)):
        wave = p.prepare_wave(first, stop)
        wave.run()
        verifier.run(wave)
    full = p._full
    si = full._args[4].index_select(0, torch.tensor([1, 3]))
    di = full._args[5].index_select(0, torch.tensor([1, 3]))
    ls = torch.tensor([1], dtype=torch.int64)
    wave = p.prepare_wave(0, 2)
    wave = replace(wave, _args=(*full._args[:4], si, di, ls, *full._args[7:9], 2),
                   _grid=(wave._grid[0], 1, *wave._grid[2:]))
    wave.run()
    verifier.run(wave)
for count in (1, 2, 17, 144):
    k.zero_byte_ranges([(0, 4097)] * count, torch.device('cpu'))
assert misses == before_misses
for fn in (k._translate_slabs, k._zero_byte_ranges, _verify_slabs):
    assert set(fn.device_caches[0][0]) == keys[id(fn)]
    assert fn.__name__ in launches
assert not torch.cuda.is_initialized()
"""
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "TRITON_INTERPRET": "0",
        "TRITON_CACHE_DIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
    }
    result = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("failure", [False, True])
def test_gpu_callback_nested_in_cpu_compile(startup, failure):
    from torch._dynamo.callback import CallbackTrigger

    def profile():
        with startup.handler.install_callbacks(CallbackTrigger.DYNAMO, "outer"):
            assert not startup.gate.held
            try:
                with startup.handler.install_callbacks(CallbackTrigger.TRITON_AUTOTUNING, "autotune"):
                    assert startup.gate.held
                    with startup.handler.install_callbacks(CallbackTrigger.CUDAGRAPH_RECORDING, "nested"):
                        assert startup.gate.held
                        if failure:
                            raise ValueError("benchmark failed")
            except ValueError:
                assert failure
            assert not startup.gate.held
        assert startup.gate.held

    startup.profile(profile)()
    assert startup.gate.ops == ["want", "done", "want", "done", "want", "done"]


@pytest.mark.parametrize("graph", [False, True])
def test_gpu_timer_and_graph_warmup_hold_turn(startup, monkeypatch, graph):
    from torch._inductor.runtime import benchmarking

    benchmarker = benchmarking.benchmarker
    if graph and not hasattr(benchmarker, "benchmark_gpu_with_cuda_graph"):
        pytest.skip("CUDA graph benchmark helper is absent in this Torch release")
    launches = []

    def launch():
        assert startup.gate.held
        launches.append("launch")

    def do_bench(fn, **kwargs):
        assert startup.gate.held
        fn()
        return 17.0

    monkeypatch.setattr(benchmarker, "triton_do_bench", do_bench)
    inductor = isinstance(benchmarker, benchmarking.InductorBenchmarker)
    if inductor:
        monkeypatch.setitem(vars(benchmarker), "L2_cache_size", 1024)
        event = NS(record=lambda: startup.gate.sync(), elapsed_time=lambda other: 17.0)
        monkeypatch.setattr(benchmarker, "get_event_pairs", lambda n, **kw: [(event, event)] * n)
        monkeypatch.setattr(
            benchmarking, "get_interface_for_device", lambda *a: NS(synchronize=startup.gate.sync), raising=False
        )
        empty = torch.empty

        def buffer(*args, **kwargs):
            assert startup.gate.held
            return empty(*args, **{**kwargs, "device": "cpu"})

        monkeypatch.setattr(torch, "empty", buffer)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: NS(replay=launch))
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **kw: contextlib.nullcontext())
    name = "benchmark_gpu_with_cuda_graph" if graph else "benchmark_gpu"
    original = getattr(benchmarker, name)

    def profile():
        with compiling(startup):
            assert (
                getattr(benchmarker, name)(launch, estimation_iters=1, memory_warmup_iters=1, benchmark_iters=1) == 17.0
            )
            assert not startup.gate.held

    startup.profile(profile)()
    assert launches == ["launch"] * ((3 if inductor else 1) + (2 if graph else 0))
    assert getattr(benchmarker, name) == original
    assert startup.gate.ops == ["want", "done", "want", "done", "want", "done"]


@pytest.mark.parametrize("subprocess", [False, True])
def test_algorithm_benchmark_setup_and_launch_hold_turn(startup, monkeypatch, subprocess):
    from torch._inductor import autotune_process, config
    from torch._inductor.select_algorithm import AlgorithmSelectorCache as Selector

    seen = []

    def gpu(stage, result):
        def run(*a, **kw):
            assert startup.gate.held, stage
            seen.append(stage)
            return result

        return run

    monkeypatch.setattr(Selector, "get_inputs", gpu("allocate inputs", NS()))
    monkeypatch.setattr(Selector, "benchmark_choices", gpu("launch choices", {}))
    monkeypatch.setattr(autotune_process, "benchmark_in_sub_process", gpu("subprocess joined", {}))
    original = inspect.getattr_static(Selector, "benchmark_in_current_process")

    def profile():
        with compiling(startup), config.patch(autotune_in_subproc=subprocess):
            benchmark = Selector.make_benchmark_fn([], [], None, None)
            assert not startup.gate.held
            assert benchmark([]) == {}
            assert not startup.gate.held
        assert startup.gate.held

    startup.profile(profile)()
    assert seen == ["allocate inputs", "launch choices"] + (["subprocess joined"] if subprocess else [])
    assert inspect.getattr_static(Selector, "benchmark_in_current_process") is original
    assert startup.gate.ops == ["want", "done", "want", "done", "want", "done"]


@pytest.mark.parametrize("combo", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_scheduler_benchmark_warmup_holds_turn(startup, monkeypatch, tmp_path, combo, failure):
    from torch._inductor.codegen import triton as codegen
    from torch._inductor.virtualized import V

    seen = []

    def inputs():
        assert startup.gate.held, "benchmark input allocation escaped turn"
        seen.append("allocate")
        return []

    def launch(args):
        assert startup.gate.held, "initial benchmark launch escaped turn"
        seen.append("launch")
        if failure:
            raise ValueError("benchmark failed")

    probe = ModuleType("benchmark_probe")
    probe.get_args, probe.call = inputs, launch
    probe.triton_ = NS(clone_args=lambda *a: ([], {}), launchers=[NS(n_spills=100)])
    monkeypatch.setitem(sys.modules, probe.__name__, probe)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    source = f"# {tmp_path}\nfrom benchmark_probe import get_args, call, triton_\n"
    mod = codegen.PyCodeCache.load(source)
    monkeypatch.setattr(codegen, "preserve_rng_state", contextlib.nullcontext)
    monkeypatch.setattr(codegen, "get_interface_for_device", lambda *a: NS(device=lambda *a: contextlib.nullcontext()))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "empty_cache"):
        monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    nodes = [NS(get_name=lambda: "node", get_nodes=lambda: [NS(get_name=lambda: "node")]) for _ in range(2)]
    holder = NS(generate_combo_kernel_code=lambda **kw: [(source, None, nodes)])
    graph = NS(
        removed_buffers=set(),
        inplaced_to_remove=set(),
        device_type="cuda",
        get_current_device_or_throw=lambda: torch.device("cuda"),
    )
    fn = codegen.TritonScheduling.benchmark_combo_kernel
    extra = ({},) if "node_benchmark_results" in inspect.signature(fn).parameters else ()

    def profile():
        with compiling(startup), V.set_graph_handler(graph):
            try:
                if combo:
                    codegen.TritonScheduling.benchmark_combo_kernel(holder, nodes, *extra)
                else:
                    codegen.TritonScheduling.benchmark_codegened_module(holder, mod)
            except ValueError:
                assert failure
            assert not startup.gate.held
        assert startup.gate.held

    startup.profile(profile)()
    assert seen == ["allocate", "launch"]
    assert startup.gate.ops == ["want", "done"] * 3


def test_triton_autotune_reset_and_bench_hold_turn(startup):
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    calls = []

    def reset(*a, **kw):
        assert startup.gate.held, "autotune zero/reset escaped turn"
        calls.append("reset")

    holder = NS(inductor_meta={}, compile_id=None, is_backward=False, launchers=[], reset_to_zero_args=reset)

    def profile():
        with compiling(startup):
            assert CachingAutotuner.benchmark_all_configs(holder) == {}
            assert not startup.gate.held

    startup.profile(profile)()
    assert calls == ["reset"]


@pytest.mark.parametrize("batch", [1, 16])
@pytest.mark.parametrize("failure", [False, True])
def test_cold_cute_both_backends(startup, monkeypatch, batch, failure):
    import vllm

    if int(vllm.__version__.split(".")[1]) < 26:
        pytest.skip("CuTe router requires 0.26+")
    ll = importlib.import_module("vllm.model_executor.kernels.linear.cute_dsl.ll_bf16")
    gemm = ll.LLBf16Gemm()
    seen = []

    def compile_key(key):
        assert not startup.gate.held
        seen.append(key.backend)
        if failure:
            raise ValueError("cold compile failed")

        def launch(*args):
            assert startup.gate.held
            seen.append("launch")

        if key.backend == "splitk":
            gemm._splitk_cache[key.split_k, key.num_stages] = launch
        else:
            gemm._compiled_cache[key.M, key.K, key.bs] = launch

    monkeypatch.setattr(gemm, "_compile_dotprod", compile_key)
    monkeypatch.setattr(gemm, "_compile_splitk", compile_key)
    monkeypatch.setattr(gemm, "_validate_inputs", lambda *a: None)
    monkeypatch.setattr(ll, "_stream", lambda: 0)
    original = ll.LLBf16Gemm.compile

    def profile():
        try:
            gemm(torch.empty(batch, 7168, dtype=torch.bfloat16), torch.empty(256, 7168, dtype=torch.bfloat16))
        except ValueError:
            assert failure
        assert startup.gate.held

    startup.profile(profile)()
    assert seen == [("dotprod" if batch == 1 else "splitk")] + ([] if failure else ["launch"])
    assert ll.LLBf16Gemm.compile is original


@pytest.mark.parametrize("failure", [False, True])
def test_real_profile_tail_releases_only_gc(startup, monkeypatch, failure):
    import vllm

    path = Path(vllm.__file__).parent / "v1/worker/gpu_model_runner.py"
    tree = ast.parse(path.read_text())
    fn = next(
        n
        for cl in tree.body
        if isinstance(cl, ast.ClassDef) and cl.name == "GPUModelRunner"
        for n in cl.body
        if isinstance(n, ast.FunctionDef) and n.name == "profile_run"
    )
    first = next(
        i
        for i, n in enumerate(fn.body)
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Tuple)
        and ast.unparse(n.targets[0]) == "(hidden_states, last_hidden_states)"
    )
    fn.body, fn.decorator_list = fn.body[first:], []
    scope = {"__name__": "vllm.v1.worker.gpu_model_runner", "gc": gc, "get_pp_group": lambda: NS(is_last_rank=True)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    calls = []

    def forward(*a, **kw):
        assert startup.gate.held
        calls.append("forward")
        return None, None

    def sampler(*a):
        assert startup.gate.held
        calls.append("sampler")
        gc.collect("sampler")

    def collect(where="tail"):
        calls.append(where)
        assert startup.gate.held == (where == "sampler")
        if failure and where == "tail":
            raise ValueError("collect failed")
        return 7

    monkeypatch.setattr(gc, "collect", collect)
    runner = NS(
        _dummy_run=forward,
        max_num_tokens=8,
        is_pooling_model=False,
        _dummy_sampler_run=sampler,
        _sync_device=lambda: None,
        encoder_cache={},
    )

    def profile():
        try:
            scope["profile_run"](runner)
        except ValueError:
            assert failure
        assert not startup.gate.held, "profile tail must not reacquire an empty turn"

    startup.profile(profile)()
    assert calls == ["forward", "sampler", "sampler", "tail"]
    assert gc.collect is collect
    assert [op for op, _ in startup.gate.events if op != "sync"] == ["want", "done"]


@pytest.mark.parametrize("peer_compiles", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_benchmark_rejoins_rank_turn(startup, monkeypatch, peer_compiles, failure):
    from torch._dynamo.callback import CompilationCallbackHandler, CallbackTrigger

    async def run():
        loop = asyncio.get_running_loop()
        serving = threading.Event()
        serving.set()
        ready = threading.Barrier(2, timeout=5)
        benchmark_requested, peer_done = threading.Event(), threading.Event()
        errors, expired, events = [], [], []

        async def old_call(kind, method):
            (serving.clear if method == "veer_yield" else serving.set)()
            return True

        gate = Gate(
            NS(waiting=lambda: False, unstarted=lambda: 0, turn_admit=asyncio.Event(), token_gaps=[], tpot=lambda *a: None, phase=lambda *a, **kw: None),
            NS(call=old_call),
            2,
            r_tpot=1e9,
            lease_s=15,
        )
        gate._expire = lambda: expired.append(True)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

        def rank_main(rank):
            spec = importlib.util.spec_from_file_location(f"autotune_rank_{rank}", startup.worker.__file__)
            worker = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(worker)
            worker.GATE = "fake://startup"
            handler = CompilationCallbackHandler()
            worker._compile_callback_handler = lambda: handler
            worker.vllm_adapter = NS(shim=NS(compile_turn=lambda *a: contextlib.nullcontext()))

            def call(op, what):
                events.append((rank, op))
                if rank == 0 and op == "resume":
                    benchmark_requested.set()
                asyncio.run_coroutine_threadsafe(rank_request(gate, rank, op, what), loop).result(5)

            worker._gate = call
            local = NS(handler=handler, args=startup.args)
            try:
                with worker.turn("profile_run"):
                    if rank == 0:
                        with compiling(local):
                            ready.wait()
                            try:
                                with handler.install_callbacks(CallbackTrigger.TRITON_AUTOTUNING, "autotune"):
                                    assert not serving.is_set(), "benchmark overlaps old decode"
                                    with compiling(local):
                                        assert peer_done.wait(5)
                                        assert serving.is_set()
                                    assert not serving.is_set()
                                    if failure:
                                        raise ValueError("benchmark failed")
                            except ValueError:
                                assert failure
                            assert peer_done.wait(5)
                            assert serving.is_set(), "CPU compile after benchmark kept GPUs"
                        assert not serving.is_set()
                    else:
                        with compiling(local) if peer_compiles else contextlib.nullcontext():
                            ready.wait()
                            assert benchmark_requested.wait(5)
                        assert not serving.is_set()
                if rank == 1:
                    peer_done.set()
            except BaseException as error:
                errors.append((rank, repr(error)))
                peer_done.set()

        threads = [threading.Thread(target=rank_main, args=(rank,), daemon=True) for rank in (0, 1)]
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            await asyncio.sleep(0.001)
        if gate.lease is not None:
            gate.lease.cancel()
        assert not errors, (errors, events)
        assert not expired
        assert serving.is_set()
        assert [op for rank, op in events if rank == 0] == [
            "want",
            "yield",
            "resume",
            "yield",
            "resume",
            "yield",
            "resume",
            "done",
        ]
        assert [op for rank, op in events if rank == 1] == (
            ["want", "yield", "resume", "done"] if peer_compiles else ["want", "done"]
        )

    asyncio.run(run())


def test_foreign_gpu_callback_does_not_change_owner_scope(startup):
    from torch._dynamo.callback import CallbackTrigger

    errors = []
    original = startup.handler.install_callbacks

    def foreign():
        try:
            with startup.handler.install_callbacks(CallbackTrigger.TRITON_AUTOTUNING, "foreign"):
                assert not startup.gate.held
        except BaseException as error:
            errors.append(error)

    def profile():
        with compiling(startup):
            thread = threading.Thread(target=foreign)
            thread.start()
            thread.join(5)
            assert not thread.is_alive()
            assert not errors
            assert not startup.gate.held
        assert startup.gate.held

    startup.profile(profile)()
    assert startup.handler.install_callbacks == original
    assert startup.gate.ops == ["want", "done", "want", "done"]


def test_compile_gpu_boundary(startup, monkeypatch):
    import vllm

    if int(vllm.__version__.split(".")[1]) < 22:
        pytest.skip("single-size Range API requires 0.22+")
    from torch._dynamo.callback import CallbackTrigger
    from vllm.compilation import decorators
    from vllm.compilation.backends import CompilerManager
    from vllm.compilation.compiler_interface import InductorAdaptor
    from vllm.config import CompilationMode
    from vllm.config.utils import Range

    def compile_fx(graph, inputs, *, inner_compile, config_patches):
        assert config_patches["max_autotune"]
        with startup.handler.install_callbacks(CallbackTrigger.TRITON_AUTOTUNING, "autotune-probe"):
            assert startup.gate.held, "GPU autotuning has no turn"
        return lambda *args: None

    monkeypatch.setattr(
        importlib.import_module("torch._inductor.compile_fx"),
        "compile_fx",
        compile_fx,
    )
    manager = NS(
        load=lambda *a: None,
        compiler=InductorAdaptor(),
        loaded_artifacts={},
        compile_context=lambda *a: contextlib.nullcontext(),
    )
    cfg = NS(
        compilation_config=NS(mode=CompilationMode.NONE),
        compile_debug_dump_path=lambda: None,
    )

    def profile():
        with decorators.monitor_torch_compile(cfg):
            CompilerManager.compile(
                manager,
                None,
                [],
                {"force_disable_caches": True},
                NS(compilation_time=0),
                Range(start=1, end=1),
            )

    startup.profile(profile)()


def test_cold_cute_compile_returns_turn(startup, monkeypatch):
    import vllm

    if int(vllm.__version__.split(".")[1]) < 26:
        pytest.skip("ll_bf16 requires 0.26+")
    ll = importlib.import_module("vllm.model_executor.kernels.linear.cute_dsl.ll_bf16")
    gemm = ll.LLBf16Gemm()

    def compile_dotprod(key):
        assert not startup.gate.held, "CuTe CPU compile holds the turn"

        def launch(*args):
            assert startup.gate.held

        gemm._compiled_cache[key.M, key.K, key.bs] = launch

    monkeypatch.setattr(gemm, "_compile_dotprod", compile_dotprod)
    monkeypatch.setattr(gemm, "_validate_inputs", lambda *a: None)
    monkeypatch.setattr(ll, "_stream", lambda: 0)
    startup.profile(
        lambda: gemm(
            torch.empty(1, 7168, dtype=torch.bfloat16),
            torch.empty(256, 7168, dtype=torch.bfloat16),
        )
    )()


@pytest.mark.parametrize("combo", [False, True])
@pytest.mark.parametrize("failure", [None, "module", "precompile"])
def test_real_module_load_and_first_call(startup, monkeypatch, tmp_path, combo, failure):
    from torch._inductor import config
    from torch._inductor.codegen import triton as codegen
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from torch._inductor.virtualized import V

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    calls = []

    def check(stage, held):
        assert startup.gate.held == held, stage
        calls.append(stage)
        if stage == failure:
            raise ValueError(f"{stage} failed")

    kernel = CachingAutotuner.__new__(CachingAutotuner)
    kernel.__dict__.update(
        lock=threading.RLock(),
        launchers=[],
        compile_results=[],
        configs=[NS()],
        _plugins=[],
        _cached_launcher=None,
        _cache_eligible=False,
        triton_interpret=False,
        inductor_meta={},
        triton_meta={},
        dump_launch_params=False,
        dump_launch_tensors=False,
        mutated_arg_names=[],
        device_props=NS(type="cuda"),
    )

    def compile_config(cfg):
        check("precompile", False)
        return NS()

    def launch(*a, **kw):
        check("launch", True)

    launch.n_spills, launch.store_cubin, launch.cache_hash = 0, False, "generated"
    launch.config = NS()
    kernel._precompile_config = compile_config
    kernel._make_launchers = lambda: setattr(kernel, "launchers", [launch])
    kernel._dynamic_scale_rblock = lambda: None
    kernel._get_args_with_constexprs = lambda args, launcher: args
    kernel._pre_launch = lambda *a, **kw: None
    kernel._post_launch = lambda: None

    def clone(*args):
        check("clone", True)
        return [], {}

    kernel.clone_args = clone
    probe = ModuleType("generated_probe")
    probe.check, probe.kernel = check, kernel
    monkeypatch.setitem(sys.modules, probe.__name__, probe)
    source = """
from generated_probe import check, kernel
check("module", False)
triton_ = kernel
def get_args():
    check("allocate", True)
    return []
def call(args):
    return triton_.run(*args, stream=0)
"""
    nodes = [NS(get_name=lambda: "node", get_nodes=lambda: []) for _ in range(2)]

    def generate(self, **kw):
        check("codegen", False)
        return [(source, None, nodes)]

    monkeypatch.setattr(codegen.TritonScheduling, "generate_combo_kernel_code", generate)
    holder = codegen.TritonScheduling.__new__(codegen.TritonScheduling)
    monkeypatch.setattr(codegen, "preserve_rng_state", contextlib.nullcontext)
    monkeypatch.setattr(codegen, "get_interface_for_device", lambda *a: NS(device=lambda *a: contextlib.nullcontext()))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "empty_cache"):
        monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    def timer(fn, **kw):
        check("timer", True)
        fn()
        return 1.0

    monkeypatch.setattr(codegen.benchmarker, "benchmark", timer)
    monkeypatch.setattr(codegen.benchmarker, "triton_do_bench", timer)
    graph = NS(
        removed_buffers=set(),
        inplaced_to_remove=set(),
        device_type="cuda",
        get_current_device_or_throw=lambda: torch.device("cuda"),
    )
    original_load = inspect.getattr_static(codegen.PyCodeCache, "load")
    original_precompile = CachingAutotuner.precompile

    def profile():
        with (
            compiling(startup),
            V.set_graph_handler(graph),
            config.patch({"triton.disallow_failing_autotune_kernels_TESTING_ONLY": True}),
        ):
            try:
                if combo:
                    fn = holder.benchmark_combo_kernel
                    extra = ({},) if "node_benchmark_results" in inspect.signature(fn).parameters else ()
                    fn(nodes, *extra)
                else:
                    mod = codegen.PyCodeCache.load(source)
                    holder.benchmark_codegened_module(mod)
            except ValueError as error:
                assert str(error) == f"{failure} failed"
            else:
                assert failure is None
            assert not startup.gate.held
        assert startup.gate.held

    startup.profile(profile)()
    assert inspect.getattr_static(codegen.PyCodeCache, "load") is original_load
    assert CachingAutotuner.precompile is original_precompile
    expected = (["codegen"] if combo else []) + ["module"]
    if failure != "module":
        expected += ["allocate", "clone", "precompile"]
    if failure is None:
        expected += ["launch", "timer", "clone", "launch"]
        if combo:
            expected += ["timer", "clone"]
    assert calls == expected


def test_nested_cpu_gpu_cpu_scopes(startup):
    from torch._dynamo.callback import CallbackTrigger

    def gpu():
        return startup.handler.install_callbacks(CallbackTrigger.TRITON_AUTOTUNING, "generated")

    def profile():
        with compiling(startup), gpu():
            assert startup.gate.held
            with compiling(startup):
                assert not startup.gate.held
                with gpu():
                    assert startup.gate.held
                    with compiling(startup):
                        assert not startup.gate.held
                    assert startup.gate.held
                assert not startup.gate.held
            assert startup.gate.held
        assert startup.gate.held

    startup.profile(profile)()
    assert [op for op, _ in startup.gate.events if op != "sync"] == [
        "want",
        "yield",
        "resume",
        "yield",
        "resume",
        "yield",
        "resume",
        "yield",
        "resume",
        "yield",
        "resume",
        "done",
    ]


def test_padding_setup_needs_turn(startup, monkeypatch):
    from torch._inductor.fx_passes import pad_mm
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        a = torch.empty((2049, 1025), device="cuda", dtype=torch.float16)
        b = torch.empty((1025, 2049), device="cuda", dtype=torch.float16)
    monkeypatch.setattr(pad_mm, "is_mm_compute_bound", lambda *a: True)
    monkeypatch.setattr(pad_mm, "should_pad_bench_key", lambda *a, **k: "pad-probe")
    monkeypatch.setattr(pad_mm, "get_cached_should_pad", lambda *a: None)
    monkeypatch.setattr(pad_mm, "has_triton", lambda: True, raising=False)

    def randn(*args, **kwargs):
        assert kwargs["device"].type == "cuda"
        assert startup.gate.held, "padding CUDA randn has no turn"
        raise Reached

    monkeypatch.setattr(torch, "randn", randn)

    def profile():
        with compiling(startup):
            name = "_should_pad" if hasattr(pad_mm, "_should_pad") else "_should_pad_bench"
            getattr(pad_mm, name)(None, a, b, torch.ops.aten.mm)

    with pytest.raises(Reached):
        startup.profile(profile)()


def test_combo_cpu_load_returns_turn(startup, monkeypatch):
    from torch._inductor.codegen import triton as codegen
    from torch._inductor.virtualized import V

    def load(*args, **kwargs):
        assert not startup.gate.held, "combo CPU code-cache load holds turn"
        raise Reached

    monkeypatch.setattr(codegen.PyCodeCache, "load", classmethod(load))
    nodes = [NS(get_name=lambda: "node", get_nodes=lambda: []) for _ in range(2)]
    holder = NS(generate_combo_kernel_code=lambda **kw: [("source", None, nodes)])
    graph = NS(removed_buffers=set(), inplaced_to_remove=set())

    def profile():
        with compiling(startup), V.set_graph_handler(graph):
            fn = codegen.TritonScheduling.benchmark_combo_kernel
            extra = ({},) if "node_benchmark_results" in inspect.signature(fn).parameters else ()
            fn(holder, nodes, *extra)

    with pytest.raises(Reached):
        startup.profile(profile)()


def test_padding_leaf_hook_preserves_dynamo_random_ops(startup):
    torch._dynamo.reset()
    seen = []

    def backend(graph, inputs):
        assert not startup.gate.held
        seen.append(True)
        return graph.forward

    fn = torch.compile(lambda x: x + torch.randn_like(x), backend=backend, fullgraph=True)

    def profile():
        assert fn(torch.ones(2)).shape == (2,)
        assert startup.gate.held

    try:
        startup.profile(profile)()
        assert seen == [True]
    finally:
        torch._dynamo.reset()


def test_constant_fold_full_and_item(startup, monkeypatch):
    from torch._inductor.fx_passes import joint_graph
    from torch._subclasses.fake_tensor import FakeTensorMode

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    out = graph.call_function(torch.ops.aten.mul.Tensor, (x, 0))
    graph.output(out)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with FakeTensorMode():
        x.meta["val"] = out.meta["val"] = torch.empty(4, device="cuda")
    seen = []
    full, item = torch.full, torch.Tensor.item

    def cpu_full(*args, **kwargs):
        if str(kwargs.get("device", "")).startswith("cuda"):
            assert startup.gate.held
            seen.append("full")
            kwargs["device"] = "cpu"
        return full(*args, **kwargs)

    def cpu_item(tensor, *args):
        assert startup.gate.held
        seen.append("item")
        return item(tensor, *args)

    monkeypatch.setattr(torch, "full", cpu_full)
    monkeypatch.setattr(torch.Tensor, "item", cpu_item)
    original = joint_graph.constant_fold_uniform_value

    def profile():
        with compiling(startup), FakeTensorMode():
            joint_graph.joint_graph_passes(gm)
            assert not startup.gate.held

    startup.profile(profile)()
    assert seen[0] == "full" and "item" in seen
    assert joint_graph.constant_fold_uniform_value is original


@pytest.mark.parametrize("failure", [None, "compile", "bench"])
def test_coordesc_compile_launcher_bench_and_final_launch(startup, monkeypatch, failure):
    import triton
    from torch._inductor.runtime.hints import HeuristicType
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    seen = []

    def check(stage, held):
        assert startup.gate.held == held, stage
        seen.append(stage)
        if stage == failure:
            raise ValueError(stage)

    initial, candidate = triton.Config({"XBLOCK": 128}), triton.Config({"XBLOCK": 64})

    def launch(*args, **kwargs):
        check("launch", True)

    launch.config = candidate
    launch.n_regs = launch.n_spills = launch.shared = 0
    launch.store_cubin, launch.cache_hash = False, "partition"

    def make_launcher():
        check("make_launcher", False)
        return launch

    def compile_config(self, cfg):
        check("compile", False)
        assert cfg is candidate
        return NS(make_launcher=make_launcher)

    def bench(self, launcher, *args, **kwargs):
        check("bench", True)
        launcher()
        return 1.0

    def tune(benchmark, config, unused):
        benchmark(candidate)
        return candidate

    monkeypatch.setattr(CachingAutotuner, "_precompile_config", compile_config)
    monkeypatch.setattr(CachingAutotuner, "bench", bench)
    kernel = CachingAutotuner.__new__(CachingAutotuner)
    kernel.__dict__.update(
        lock=threading.RLock(),
        launchers=[NS(config=initial)],
        _plugins=[],
        _cached_launcher=None,
        _cache_eligible=False,
        triton_interpret=False,
        triton_meta={},
        inductor_meta={"coordinate_descent_tuning": True},
        dump_launch_params=False,
        dump_launch_tensors=False,
        device_props=NS(type="cuda"),
        heuristic_type=HeuristicType.POINTWISE,
        deterministic_mode=False,
        compile_id=None,
        is_backward=False,
        fn=NS(fn=object(), src="partition"),
        coordesc_tuner=NS(autotune=tune),
        save_cache_hook=None,
        size_hints=[],
        filename=None,
    )
    kernel._get_args_with_constexprs = lambda args, launcher: args
    kernel._pre_launch = lambda *args, **kwargs: None
    kernel._post_launch = lambda: None
    original = CachingAutotuner.coordinate_descent_tuning

    def profile():
        with compiling(startup):
            if failure:
                with pytest.raises(ValueError, match=failure):
                    kernel.run(stream=0)
            else:
                kernel.run(stream=0)
            assert not startup.gate.held
        assert startup.gate.held

    startup.profile(profile)()
    expected = ["compile", "make_launcher", "bench", "launch", "launch"]
    assert seen == (expected[: expected.index(failure) + 1] if failure else expected)
    assert CachingAutotuner.coordinate_descent_tuning is original


@pytest.mark.parametrize("nested_gpu", [False, True])
def test_mixed_combo_partitions_do_not_resume_after_cpu_load(startup, monkeypatch, tmp_path, nested_gpu):
    from torch._inductor.codegen import triton as codegen
    from torch._inductor.fx_passes import joint_graph, pad_mm
    from torch._inductor.virtualized import V

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    nodes = [NS(get_name=lambda: "node", get_nodes=lambda: []) for _ in range(2)]
    sources = [f"# {tmp_path} partition {i}\n" for i in range(3)]
    modules = [codegen.PyCodeCache.load(src) for src in sources]
    for mod in modules[1:]:
        with open(mod.__file__.removesuffix(".py") + ".kernel_perf", "w") as cache:
            cache.write("0.5 0.0")
    seen = []

    def gpu(stage):
        assert startup.gate.held, stage
        seen.append(stage)

    def get_args():
        gpu("allocate")
        return []

    modules[0].get_args = get_args
    modules[0].call = lambda args: gpu("launch")
    modules[0].triton_ = NS(clone_args=lambda *a: ([], {}), launchers=[NS(n_spills=100)])
    original_load = codegen.PyCodeCache.load

    def load(cls, source, *args, **kwargs):
        assert not startup.gate.held
        seen.append("load")
        return original_load(source, *args, **kwargs)

    monkeypatch.setattr(codegen.PyCodeCache, "load", classmethod(load))

    def generate(self, **kwargs):
        assert getattr(pad_mm, pad_name)() is False
        if nested_gpu:
            joint_graph.constant_fold_uniform_value(None)
            assert not startup.gate.held
        return [(src, None, nodes) for src in sources]

    monkeypatch.setattr(joint_graph, "constant_fold_uniform_value", lambda gm: gpu("fold"))
    pad_name = "_should_pad" if hasattr(pad_mm, "_should_pad") else "_should_pad_bench"
    monkeypatch.setattr(pad_mm, pad_name, lambda: False)
    monkeypatch.setattr(codegen.TritonScheduling, "generate_combo_kernel_code", generate)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: gpu("empty_cache"))
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "empty_cache"):
        monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: gpu("empty_cache"))
    holder = codegen.TritonScheduling.__new__(codegen.TritonScheduling)
    graph = NS(
        removed_buffers=set(),
        inplaced_to_remove=set(),
        device_type="cuda",
        get_current_device_or_throw=lambda: torch.device("cuda"),
    )

    def profile():
        with compiling(startup), V.set_graph_handler(graph):
            start = len(startup.gate.events)
            fn = holder.benchmark_combo_kernel
            extra = ({},) if "node_benchmark_results" in inspect.signature(fn).parameters else ()
            fn(nodes, *extra)
            assert [op for op, _ in startup.gate.events[start:] if op != "sync"] == (
                ["resume", "yield"] * (2 if nested_gpu else 1)
            )
            assert not startup.gate.held

    startup.profile(profile)()
    cleanup = ["empty_cache"] if "empty_cache" in inspect.getsource(holder.benchmark_combo_kernel) else []
    assert seen == (["fold"] if nested_gpu else []) + ["load", "allocate", "launch"] + cleanup + ["load", "load"]
    assert modules[0].get_args is get_args


@pytest.mark.parametrize("peer_finishes", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_cached_peer_and_cold_coordesc(startup, monkeypatch, tmp_path, peer_finishes, failure):
    import triton
    from torch._dynamo.callback import CompilationCallbackHandler
    from torch._inductor.codegen import triton as codegen
    from torch._inductor.runtime.hints import HeuristicType
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from torch._inductor.virtualized import V

    local = threading.local()
    serving, peer_done = threading.Event(), threading.Event()
    serving.set()
    ready = threading.Barrier(2, timeout=5)
    forward = threading.Barrier(2, timeout=5)
    events, logical, errors, expired = [], [[], []], [], []

    def check(stage, held=True):
        assert local.held == held, stage
        if held:
            assert not serving.is_set(), stage
        if stage == "compile":
            if peer_finishes:
                assert peer_done.wait(5)
                assert serving.is_set(), "CPU coordesc blocks the old release"
            if failure:
                raise ValueError("compile")

    candidate = triton.Config({"XBLOCK": 64})

    def launch(*args, **kwargs):
        check("launch")

    launch.config = candidate
    launch.n_regs = launch.shared = 0
    launch.n_spills = 100
    launch.store_cubin, launch.cache_hash = False, "lazy-ranks"

    def make_launcher():
        check("make_launcher", False)
        return launch

    def compile_config(self, cfg):
        check("compile", False)
        return NS(make_launcher=make_launcher)

    def bench(self, launcher, *args, **kwargs):
        check("bench")
        launcher()
        return 1.0

    def tune(benchmark, config, unused):
        benchmark(candidate)
        return candidate

    monkeypatch.setattr(CachingAutotuner, "_precompile_config", compile_config)
    monkeypatch.setattr(CachingAutotuner, "bench", bench)
    monkeypatch.setattr(codegen, "preserve_rng_state", contextlib.nullcontext)
    monkeypatch.setattr(codegen, "get_interface_for_device", lambda *a: NS(device=lambda *a: contextlib.nullcontext()))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: check("sync"))
    warm_path = tmp_path / "warm.py"
    warm_path.with_suffix(".kernel_perf").write_text("0.5")

    @contextlib.contextmanager
    def capture(start, end, gpu_work, finish_profile):
        local.start, local.end, local.gpu_work = start, end, gpu_work
        yield

    @contextlib.contextmanager
    def gpu_work(**kwargs):
        with local.gpu_work(**kwargs) as acquire:
            yield acquire

    async def run():
        loop = asyncio.get_running_loop()

        async def old_call(kind, method):
            (serving.clear if method == "veer_yield" else serving.set)()
            return True

        gate = Gate(
            NS(waiting=lambda: False, unstarted=lambda: 0, turn_admit=asyncio.Event(), token_gaps=[], tpot=lambda *a: None, phase=lambda *a, **kw: None),
            NS(call=old_call),
            2,
            r_tpot=1e9,
            lease_s=15,
        )
        gate._expire = lambda: expired.append(True)

        def rank_main(rank):
            spec = importlib.util.spec_from_file_location(f"lazy_rank_{rank}", startup.worker.__file__)
            worker = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(worker)
            worker.GATE = "fake://startup"
            handler = CompilationCallbackHandler()
            worker._compile_callback_handler = lambda: handler
            worker.vllm_adapter = NS(shim=NS(compile_turn=capture))
            local.held = False

            def call(op, what):
                events.append((rank, op))
                asyncio.run_coroutine_threadsafe(rank_request(gate, rank, op, what), loop).result(5)
                local.held = op in ("want", "resume")

            worker._gate = call
            kernel = CachingAutotuner.__new__(CachingAutotuner)
            kernel.__dict__.update(
                lock=threading.RLock(),
                launchers=[NS(config=triton.Config({"XBLOCK": 128}))],
                _plugins=[],
                _cached_launcher=None,
                _cache_eligible=False,
                triton_interpret=False,
                triton_meta={},
                inductor_meta={"coordinate_descent_tuning": True},
                dump_launch_params=False,
                dump_launch_tensors=False,
                device_props=NS(type="cuda"),
                heuristic_type=HeuristicType.POINTWISE,
                deterministic_mode=False,
                compile_id=None,
                is_backward=False,
                fn=NS(fn=object(), src="partition"),
                coordesc_tuner=NS(autotune=tune),
                save_cache_hook=None,
                size_hints=[],
                filename=None,
                clone_args=lambda *a: ([], {}),
                mutated_arg_names=[],
            )
            kernel._get_args_with_constexprs = lambda args, launcher: args
            kernel._pre_launch = lambda *a, **kw: None
            kernel._post_launch = lambda: None

            def inputs():
                check("allocate")
                return []

            mod = NS(
                __file__=str(warm_path if rank else tmp_path / "cold.py"),
                get_args=inputs,
                call=lambda args: kernel.run(*args, stream=0),
                triton_=kernel,
            )
            graph = NS(device_type="cuda", get_current_device_or_throw=lambda: torch.device("cuda"))
            holder = codegen.TritonScheduling.__new__(codegen.TritonScheduling)
            try:
                with worker.turn("profile_run"):
                    with compiling(NS(handler=handler, args=startup.args)), V.set_graph_handler(graph):
                        ready.wait()
                        logical[rank].append("benchmark")
                        before = len([op for who, op in events if who == rank])
                        holder.benchmark_codegened_module(mod)
                        if rank:
                            assert len([op for who, op in events if who == rank]) == before
                        assert not local.held
                    logical[rank].append("forward")
                    check("forward")
                    if not peer_finishes:
                        forward.wait()
                logical[rank].append("done")
            except BaseException as error:
                errors.append((rank, repr(error)))
            finally:
                if rank:
                    peer_done.set()

        shim = startup.worker.vllm_adapter.shim
        with shim.compile_turn(lambda: local.start(), lambda: local.end(), gpu_work):
            threads = [threading.Thread(target=rank_main, args=(rank,), daemon=True) for rank in (0, 1)]
            for thread in threads:
                thread.start()
            while any(thread.is_alive() for thread in threads):
                await asyncio.sleep(0.001)
        if gate.lease is not None:
            gate.lease.cancel()
        assert not errors, (errors, events)
        assert not expired
        assert logical == [["benchmark", "forward", "done"]] * 2
        assert serving.is_set()

    asyncio.run(run())


tempfile.tempdir = "/tmp"


class Reached(BaseException):
    pass


def test_constant_fold_needs_turn(startup, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch._inductor.fx_passes import joint_graph

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    out = graph.call_function(torch.ops.aten.mul.Tensor, (x, 0))
    graph.output(out)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    with FakeTensorMode():
        x.meta["val"] = out.meta["val"] = torch.empty(4, device="cuda")

    seen, original_full = [], torch.full

    def full(*args, **kwargs):
        modes = torch.utils._python_dispatch._get_current_dispatch_mode_stack()
        fake = any(isinstance(m, FakeTensorMode) for m in modes)
        if fake or not str(kwargs.get("device", "cpu")).startswith("cuda"):
            return original_full(*args, **kwargs)
        seen.append((startup.gate.held, fake))
        raise Reached()

    monkeypatch.setattr(torch, "full", full)

    def profile():
        with compiling(startup), FakeTensorMode():
            joint_graph.joint_graph_passes(gm)

    with pytest.raises(Reached):
        startup.profile(profile)()
    assert seen == [(True, False)], seen


def test_coordesc_compile_returns_turn(startup):
    import triton
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner
    from torch._inductor.runtime.hints import HeuristicType

    kernel = CachingAutotuner.__new__(CachingAutotuner)
    kernel.__dict__.update(
        lock=threading.RLock(),
        launchers=[NS(config=triton.Config({"XBLOCK": 128}))],
        _plugins=[],
        _cached_launcher=None,
        _cache_eligible=False,
        triton_interpret=False,
        triton_meta={},
        inductor_meta={"coordinate_descent_tuning": True},
        dump_launch_params=False,
        dump_launch_tensors=False,
        device_props=NS(type="cuda"),
        heuristic_type=HeuristicType.POINTWISE,
        deterministic_mode=False,
        compile_id=None,
        is_backward=False,
        fn=NS(fn=object()),
        coordesc_tuner=CoordescTuner(),
    )
    target, seen = CachingAutotuner._precompile_config.__code__, []

    def trace(frame, event, arg):
        if event == "call" and frame.f_code is target:
            seen.append(startup.gate.held)
            raise Reached()
        return trace

    def profile():
        sys.settrace(trace)
        try:
            kernel.run(stream=0)
        finally:
            sys.settrace(None)

    with pytest.raises(Reached):
        startup.profile(profile)()
    assert seen == [False], seen


def _resumes(startup):
    return [op for op, _ in startup.gate.events if op == "resume"]


def test_codegened_kernel_perf_hit_takes_turn(startup, monkeypatch, tmp_path):
    from torch._inductor.codegen import triton as codegen
    from torch._inductor.virtualized import V

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    mod = codegen.PyCodeCache.load(f"# {tmp_path} empty\nx = 1\n")
    open(os.path.splitext(mod.__file__)[0] + ".kernel_perf", "w").write("0.5")
    monkeypatch.setattr(codegen, "preserve_rng_state", contextlib.nullcontext)
    monkeypatch.setattr(codegen, "get_interface_for_device", lambda *a: NS(device=lambda *a: contextlib.nullcontext()))
    graph = NS(device_type="cuda", get_current_device_or_throw=lambda: torch.device("cuda"))
    holder = codegen.TritonScheduling.__new__(codegen.TritonScheduling)
    out = {}

    def profile():
        with compiling(startup), V.set_graph_handler(graph):
            n = len(_resumes(startup))
            out["ms"] = holder.benchmark_codegened_module(mod)[0]
            out["resumes"] = len(_resumes(startup)) - n

    startup.profile(profile)()
    assert out["ms"] == 0.5
    assert out["resumes"] == 0, f"{out['resumes']} turn(s) taken for a cache hit with no GPU work"


def test_combo_all_cached_takes_turns(startup, monkeypatch, tmp_path):
    from torch._inductor.codegen import triton as codegen
    from torch._inductor.virtualized import V

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    nodes = [NS(get_name=lambda: "node", get_nodes=lambda: []) for _ in range(2)]
    srcs = [f"# {tmp_path} empty combo {i}\ntriton_ = None\n" for i in range(3)]
    for s in srcs:
        m = codegen.PyCodeCache.load(s)
        open(os.path.splitext(m.__file__)[0] + ".kernel_perf", "w").write("0.5 0.0")
    monkeypatch.setattr(
        codegen.TritonScheduling, "generate_combo_kernel_code", lambda self, **kw: [(s, None, nodes) for s in srcs]
    )
    holder = codegen.TritonScheduling.__new__(codegen.TritonScheduling)
    graph = NS(
        removed_buffers=set(),
        inplaced_to_remove=set(),
        device_type="cuda",
        get_current_device_or_throw=lambda: torch.device("cuda"),
    )
    out = {}

    def profile():
        with compiling(startup), V.set_graph_handler(graph):
            fn = holder.benchmark_combo_kernel
            extra = ({},) if "node_benchmark_results" in inspect.signature(fn).parameters else ()
            n = len(_resumes(startup))
            out["r"] = fn(nodes, *extra)
            out["resumes"] = len(_resumes(startup)) - n

    startup.profile(profile)()
    assert out["resumes"] == 0, f"{out['resumes']} turn(s) taken for 3 cached partitions"


def test_pad_mm_early_return_takes_turn(startup, monkeypatch):
    from torch._inductor.fx_passes import pad_mm
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        a = torch.empty((2049, 1025), device="cuda", dtype=torch.float16)
        b = torch.empty((1025, 2049), device="cuda", dtype=torch.float16)
    monkeypatch.setattr(pad_mm, "is_mm_compute_bound", lambda *a: False)
    out = {}

    def profile():
        with compiling(startup):
            name = "_should_pad" if hasattr(pad_mm, "_should_pad") else "_should_pad_bench"
            n = len(_resumes(startup))
            out["r"] = getattr(pad_mm, name)(None, a, b, torch.ops.aten.mm)
            out["resumes"] = len(_resumes(startup)) - n

    startup.profile(profile)()
    assert out["r"] is False
    assert out["resumes"] == 0, f"{out['resumes']} turn(s) taken with no GPU work"


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize(
    "heuristic,deterministic",
    [
        ("TEMPLATE", False),
        ("USER_AUTOTUNE", False),
        ("FIXED", False),
        ("REDUCTION", True),
        ("PERSISTENT_REDUCTION", True),
        ("SPLIT_SCAN", True),
    ],
)
def test_skipped_coordesc_never_touches_gate(startup, monkeypatch, heuristic, deterministic, capture):
    import triton
    from torch._inductor.runtime.hints import HeuristicType
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    public = CachingAutotuner.coordinate_descent_tuning
    private = getattr(CachingAutotuner, "_coordinate_descent_tuning", None)
    if heuristic not in ("TEMPLATE", "USER_AUTOTUNE") and not (
        hasattr(CachingAutotuner, "_should_coordesc_tune") or "HeuristicType.FIXED" in inspect.getsource(public)
    ):
        pytest.skip("Installed torch does not skip FIXED or deterministic reductions")

    launched, capturing = [], False
    sync = startup.gate.sync

    def guarded_sync():
        assert not capturing, "synchronize during CUDA graph capture"
        sync()

    monkeypatch.setattr(torch.cuda, "synchronize", guarded_sync)

    def launch(*args, **kwargs):
        launched.append(startup.gate.held)

    launch.config = triton.Config({"XBLOCK": 128})
    launch.store_cubin = False
    launch.n_regs = launch.n_spills = launch.shared = 0
    launch.cache_hash = "coordesc"
    kernel = CachingAutotuner.__new__(CachingAutotuner)
    kernel.__dict__.update(
        lock=threading.RLock(),
        launchers=[launch],
        configs=[launch.config],
        _plugins=[],
        _cached_launcher=None,
        _cache_eligible=False,
        triton_interpret=False,
        triton_meta={},
        inductor_meta={"coordinate_descent_tuning": True},
        dump_launch_params=False,
        dump_launch_tensors=False,
        device_props=NS(type="cuda"),
        heuristic_type=getattr(HeuristicType, heuristic),
        deterministic_mode=deterministic,
        compile_id=None,
        is_backward=False,
        fn=NS(fn=object(), __name__="coordesc_noop"),
        mutated_arg_names=[],
    )
    kernel._get_args_with_constexprs = lambda args, launcher: args
    kernel._pre_launch = lambda *a, **kw: None
    kernel._post_launch = lambda *a, **kw: None

    def profile():
        nonlocal capturing
        before = list(startup.gate.events)
        capturing = capture
        try:
            for _ in range(3):
                kernel.run(stream=0)
                assert startup.gate.events == before
                assert kernel.launchers == [launch]
                assert not getattr(launch.config, "found_by_coordesc", False)
        finally:
            capturing = False

    startup.profile(profile)()
    assert launched == [True] * 3
    assert startup.gate.events == [
        ("want", "profile_run"),
        ("sync", None),
        ("done", "profile_run"),
    ]
    assert CachingAutotuner.coordinate_descent_tuning is public
    assert getattr(CachingAutotuner, "_coordinate_descent_tuning", None) is private


@pytest.mark.parametrize("heuristic", ["TEMPLATE", "USER_AUTOTUNE"])
def test_noop_coordesc_launch_keeps_turn(startup, heuristic):
    import triton
    from torch._inductor.runtime.hints import HeuristicType
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    launched = []

    def launch(*args, **kwargs):
        launched.append(startup.gate.held)

    launch.config = triton.Config({"XBLOCK": 128})
    launch.store_cubin = False
    launch.n_regs = launch.n_spills = launch.shared = 0
    launch.cache_hash = "noop-tune"
    kernel = CachingAutotuner.__new__(CachingAutotuner)
    kernel.__dict__.update(
        lock=threading.RLock(),
        launchers=[launch],
        _plugins=[],
        _cached_launcher=None,
        _cache_eligible=False,
        triton_interpret=False,
        triton_meta={},
        configs=[launch.config],
        inductor_meta={"coordinate_descent_tuning": True},
        dump_launch_params=False,
        dump_launch_tensors=False,
        device_props=NS(type="cuda"),
        heuristic_type=getattr(HeuristicType, heuristic),
        deterministic_mode=False,
        compile_id=None,
        is_backward=False,
        fn=NS(fn=object(), __name__="triton_tem"),
        mutated_arg_names=[],
    )
    kernel._get_args_with_constexprs = lambda args, launcher: args
    kernel._pre_launch = lambda *a, **kw: None
    kernel._post_launch = lambda *a, **kw: None

    def profile():
        for _ in range(3):
            kernel.run(stream=0)

    startup.profile(profile)()
    assert launched == [True] * 3
    assert startup.gate.ops == ["want", "done"], "every warm launch yields and resumes the turn"


def test_noop_coordesc_launch_during_capture(startup, monkeypatch):
    import triton
    from torch._inductor.runtime.hints import HeuristicType
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    capturing = [False]
    sync = startup.gate.sync

    def guarded_sync():
        if capturing[0]:
            raise RuntimeError("operation not permitted when stream is capturing")
        sync()

    monkeypatch.setattr(torch.cuda, "synchronize", guarded_sync)

    def launch(*args, **kwargs):
        pass

    launch.config = triton.Config({"XBLOCK": 128})
    launch.store_cubin = False
    launch.n_regs = launch.n_spills = launch.shared = 0
    launch.cache_hash = "noop-tune"
    kernel = CachingAutotuner.__new__(CachingAutotuner)
    kernel.__dict__.update(
        lock=threading.RLock(),
        launchers=[launch],
        _plugins=[],
        _cached_launcher=None,
        _cache_eligible=False,
        triton_interpret=False,
        triton_meta={},
        configs=[launch.config],
        inductor_meta={"coordinate_descent_tuning": True},
        dump_launch_params=False,
        dump_launch_tensors=False,
        device_props=NS(type="cuda"),
        heuristic_type=HeuristicType.TEMPLATE,
        deterministic_mode=False,
        compile_id=None,
        is_backward=False,
        fn=NS(fn=object(), __name__="triton_tem"),
        mutated_arg_names=[],
    )
    kernel._get_args_with_constexprs = lambda args, launcher: args
    kernel._pre_launch = lambda *a, **kw: None
    kernel._post_launch = lambda *a, **kw: None

    def profile():
        kernel.run(stream=0)
        capturing[0] = True
        try:
            kernel.run(stream=0)
        finally:
            capturing[0] = False

    startup.profile(profile)()
