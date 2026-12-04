"""Shared shim for verified vLLM 0.23 and 0.25-0.31; v0_22 adapts graph capture.

Each patch states its target, why, and the releases it was verified on. `apply()` is called by the plugin
entry point in every vLLM process; the methods it adds to EngineCore are reached from the driver through
the engine-core utility RPC (`call_utility_async`).
"""

import contextlib
import functools
import os
from types import SimpleNamespace

import torch

try:
    from vllm.utils.hashing import get_hash_fn_by_name
except ImportError:
    from vllm.utils import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import hash_block_tokens
try:
    from vllm.v1.core.sched.interface import PauseState
except ImportError:
    import enum
    PauseState = enum.IntEnum("PauseState", "UNPAUSED PAUSED_NEW PAUSED_ALL", start=0)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
try:
    from vllm.utils.torch_utils import set_default_torch_dtype
except ImportError:
    from vllm.model_executor.model_loader.utils import set_default_torch_dtype


def _pool(core):
    return core.scheduler.kv_cache_manager.block_pool


def _external(request_id: str) -> str:
    """The router's id of an engine request: internal ids are "<external>-<8 chars>" (input_processor.py)."""
    return request_id.rsplit("-", 1)[0]


def _touch(pool, blocks) -> None:
    """BlockPool.touch of one list of blocks."""
    pool.touch(blocks)


# Patch: EngineCore.veer_freeze (new method).
# Why: stop scheduling at a step boundary and export every unfinished request. Uses
#   scheduler.set_pause_state(PauseState.PAUSED_ALL) - the core of pause_scheduler(mode="keep") without its
#   wait-for-idle Future (never completes while requests are paused) and cache reset (would drop the prefix
#   cache); scheduler.requests; Request.{request_id, prompt_token_ids, output_token_ids, num_computed_tokens};
#   kv_cache_manager.get_block_ids. Internal request ids are "<external>-<8 chars>" (input_processor.py).
#   With async scheduling a batch may still be in flight (EngineCore.batch_queue) and its sampled tokens not yet
#   applied (Request.num_output_placeholders > 0). Returns None then: has_work() stays true while batch_queue is
#   non-empty, so the busy loop finishes that batch under PAUSED_ALL, and the router calls again (a step later).
#   Then every rank synchronizes its device (worker veer_sync via the executor's collective_rpc), in the same
#   call to save a round trip.
# Verified: 0.30.0, 0.31.0 (batch_queue, num_output_placeholders, has_work also in 0.25.0, 0.27.0, 0.29.0).
def veer_freeze(self) -> list[dict] | None:
    if not veer_yield(self):
        return None
    self.model_executor.collective_rpc("veer_sync")  # every rank's device work done: no late KV write
    out = []
    for req in self.scheduler.requests.values():
        if req.is_finished():
            continue
        # one block list per KV cache group (a model that mixes attention types has several); "blocks" is the
        # first group's, "more" the others'
        groups = self.scheduler.kv_cache_manager.get_block_ids(req.request_id) if req.num_computed_tokens else ([],)
        out.append({"id": _external(req.request_id), "prompt": list(req.prompt_token_ids),
                    "output": list(req.output_token_ids), "computed": req.num_computed_tokens,
                    "blocks": list(groups[0]), "more": [list(g) for g in groups[1:]]})
    return out


# Patch: EngineCore.veer_yield (new method), the first half of veer_freeze.
# Why: hand the GPUs to the new release for one start-up turn (upgrade.Gate) at a step boundary: stop
#   scheduling, and report True once no batch is in flight (its outputs were copied back, so the device is
#   idle). veer_unfreeze resumes. Same internals as veer_freeze. Verified: 0.30.0, 0.31.0.
def veer_yield(self) -> bool:
    self.scheduler.set_pause_state(PauseState.PAUSED_ALL)
    return not self.batch_queue and not any(r.num_output_placeholders for r in self.scheduler.requests.values())


# Patch: EngineCore.veer_unfreeze (new method).
# Why: roll back a failed pause, or end a start-up turn: the frozen old release schedules again.
#   scheduler.set_pause_state(UNPAUSED), the core of resume_scheduler(). Verified: 0.30.0, 0.31.0.
def veer_unfreeze(self) -> None:
    self.scheduler.set_pause_state(PauseState.UNPAUSED)


# Patch: EngineCore.veer_inject(records) and veer_unpin(ids) (new methods).
# Why: make preserved KV blocks findable by this engine's own prefix lookup. For each record, hash its full,
#   computed blocks with this release's hasher (hash_block_tokens + the configured hash function, the same
#   chain get_request_block_hasher builds for text-only requests), pin them with BlockPool.touch and register
#   them with BlockPool.cache_full_blocks (which reads only `request.block_hashes`). Blocks already cached
#   (prefixes shared by several requests) are only pinned again. Unpin returns them with free_blocks, so they
#   stay cached until evicted.
# Verified: 0.30.0, 0.31.0 (hash_block_tokens, cache_full_blocks, touch and free_blocks identical in both).
def veer_inject(self, records: list[dict], unpin_all: bool = False) -> dict:
    pool, bs = _pool(self), self.vllm_config.cache_config.block_size
    assert not getattr(pool, "enable_kv_cache_events", False), "KV events are unsupported for adoption"
    fn = get_hash_fn_by_name(self.vllm_config.cache_config.prefix_caching_hash_algo)
    pins = self.__dict__.setdefault("_veer_pins", {})
    adopt = self.scheduler.__dict__.setdefault("_veer_adopt", {})
    hashed = 0
    for rec in records:
        base, attempt = rec["id"].rsplit("#", 1)
        if rec["more"]:  # several KV cache groups: the continuation takes every group's blocks as they are
            groups = [[pool.blocks[b] for b in g] for g in (rec["blocks"], *rec["more"])]
            _touch(pool, [b for g in groups for b in g if not b.is_null])
            adopt[f"{base}#{int(attempt) + 1}"] = (groups, rec["computed"])
            continue
        tokens = rec["prompt"] + rec["output"]
        n = min(rec["computed"] // bs, len(rec["blocks"]))
        blocks = [pool.blocks[b] for b in rec["blocks"][:n]]
        hashes, parent = [], None
        for i in range(n):
            parent = hash_block_tokens(fn, parent, tokens[i * bs:(i + 1) * bs], None)
            hashes.append(parent)
        cached = 0
        while cached < n and blocks[cached].block_hash is not None:
            cached += 1
        assert all(b.block_hash is None for b in blocks[cached:]), f"{rec['id']}: non-prefix block already cached"
        partial = [pool.blocks[rec["blocks"][n]]] if rec["computed"] % bs and n < len(rec["blocks"]) else []
        _touch(pool, blocks + partial)
        pool.cache_full_blocks(SimpleNamespace(block_hashes=hashes, request_id=rec["id"]), blocks, cached, n, bs, 0)
        if rec["computed"]:  # the continuation (next attempt) takes these blocks at admission
            adopt[f"{base}#{int(attempt) + 1}"] = ([blocks + partial], rec["computed"])
        elif blocks or partial:  # nothing computed yet: a plain new request (vLLM asserts that a request with
            #                      assigned blocks gets none from the prefix cache)
            pins[rec["id"]] = blocks + partial
        hashed += n - cached
    if unpin_all:  # same call as veer_unpin_all, to save a round trip in the pause
        veer_unpin_all(self)
    return {"records": len(records), "hashed_blocks": hashed, "pinned_blocks": sum(len(b) for b in pins.values()),
            "direct": len(adopt)}


# Patch: Scheduler.add_request (wrapped). Direct install of a moved request.
# Why: through the prefix cache a moved request re-enters with only its full blocks; the new release then
#   recomputes the tail (the partial block) by prefill, which is not bitwise what decode wrote. Instead the
#   continuation is admitted as vLLM admits a request whose KV a connector has already loaded: WAITING with
#   num_computed_tokens > 0 and its blocks assigned (the scheduler's KV-transfer branch), so its first step
#   computes only the uncomputed tokens over the adopted blocks, partial block included. Uses
#   kv_cache_manager.coordinator.single_type_managers[i].{req_to_blocks, num_cached_block}, one per KV cache
#   group, and Request.prefill_stats.set (so the adopted tokens are reported as cached). With several groups
#   (sliding-window next to full attention, e.g. Gemma 4) every group's block list is installed as exported,
#   null blocks (outside the window) included, and veer_inject does not register the blocks in the prefix
#   cache: the request owns them, but a later request cannot share that prefix.
# Verified: 0.30.0, 0.31.0 (internals also present in 0.25.0, 0.27.0, 0.29.0; AsyncScheduler does not override).
_add_request = Scheduler.add_request


def _veer_add_request(self, request) -> None:
    rec = self.__dict__.get("_veer_adopt", {}).pop(_external(request.request_id), None)
    if rec is not None and request.request_id not in self.requests:
        groups, computed = rec
        for mgr, blocks in zip(self.kv_cache_manager.coordinator.single_type_managers, groups, strict=True):
            mgr.req_to_blocks[request.request_id] = list(blocks)
            mgr.num_cached_block[request.request_id] = computed // mgr.block_size  # a group has its own block size
        request.num_computed_tokens = computed
        if getattr(request, "prefill_stats", None) is not None:
            request.prefill_stats.set(num_prompt_tokens=request.num_prompt_tokens, num_local_cached_tokens=computed,
                                      num_external_cached_tokens=0)
    _add_request(self, request)


def veer_unpin(self, ids: list[str]) -> int:
    pins = self.__dict__.get("_veer_pins", {})
    n = 0
    for i in ids:
        blocks = pins.pop(i, [])
        _pool(self).free_blocks(reversed(blocks))  # tail first: evicted first
        n += len(blocks)
    return n


# Patch: EngineCore.veer_pin_all() and veer_unpin_all() (new methods).
# Why: fast handoff. A new engine maps the live KV *before* the pause, so its block pool must own no
#   block until the handoff: pin_all touches every free block (BlockPool.touch), unpin_all frees exactly
#   those after the exported requests were injected. Same public BlockPool methods as above.
# Verified: 0.30.0, 0.31.0 (and present in 0.25-0.29).
def veer_pin_all(self) -> int:
    pool = _pool(self)
    free = [b for b in pool.blocks if b.ref_cnt == 0 and not b.is_null]
    _touch(pool, free)
    self.__dict__["_veer_all"] = free
    return len(free)


def veer_unpin_all(self) -> int:
    if os.environ.get("VEER_ROLE") == "attach-translate":
        from veer.rpc import collective
        collective(self, "veer_xlate_enable", (), 30)
    blocks = self.__dict__.pop("_veer_all", [])
    _pool(self).free_blocks(blocks)
    return len(blocks)


def kv_allocation(worker):
    return contextlib.nullcontext()


# Patch: skip_graph_memory_profile(model_runner): GPUModelRunner.profile_cudagraph_memory returns 0 on this instance.
# Why: before sizing the KV cache, vLLM captures every piecewise CUDA graph once only to measure its memory
#   (Worker.determine_available_memory; VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 ignores the estimate but
#   still runs the captures). An attaching release's KV size is the keeper's, not vLLM's estimate, so the pass
#   only competes with the serving release for the GPU.
# Verified: 0.27.0, 0.29.0, 0.30.0, 0.31.0 (gpu_worker.py calls self.model_runner.profile_cudagraph_memory()).
def skip_graph_memory_profile(model_runner) -> None:
    assert callable(getattr(model_runner, "profile_cudagraph_memory", None)), "no profile_cudagraph_memory to skip"
    model_runner.profile_cudagraph_memory = lambda: 0


# Patch: ExpertMapManager.__init__ (wrapped, only while a model is built on the meta device).
# Why: Veer builds the model on the meta device (shapes, no data). With expert parallelism, vLLM computes
#   each rank's expert placement tables in this constructor and reads them back (torch.where), which the meta
#   device cannot do. They are small index tables, not weights, so they are built on `real` instead (the
#   rank's GPU in the engine, as a stock load does; the CPU in the preflight).
# Verified: 0.30.0, 0.31.0 (class also present in 0.25.0, 0.27.0, 0.29.0).
@contextlib.contextmanager
def meta_build(real: str):
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager

    init = ExpertMapManager.__init__

    def on_real(self, *args, **kwargs):
        with torch.device(real):
            init(self, *args, **kwargs)

    ExpertMapManager.__init__ = on_real
    try:
        with torch.device("meta"):
            yield
    finally:
        ExpertMapManager.__init__ = init


def _gptoss_backend(method):
    if type(method).__name__ == "GptOssMxfp4MoEMethod":
        return method.mxfp4_backend.name
    return None


@contextlib.contextmanager
def _gptoss_kernel_state(model, *, meta=False):
    """TRTLLM W4A16 stores converted tensors on the layer. Recreate only engine-local state."""
    from unittest.mock import patch

    def rebuild(layer):
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import make_mxfp4_moe_kernel

        method = layer.quant_method
        if meta:
            # Both releases preserve all six shapes. Their converted scale and bias dtypes change.
            for name, dtype in (("w13_weight_scale", torch.float8_e4m3fn),
                                ("w2_weight_scale", torch.float8_e4m3fn),
                                ("w13_bias", torch.float32), ("w2_bias", torch.float32)):
                param = getattr(layer, name)
                assert param.is_meta
                setattr(layer, name, torch.nn.Parameter(param.to(dtype), requires_grad=False))
            return
        method.moe_quant_config = method.get_fused_moe_quant_config(layer)
        method.moe_kernel = make_mxfp4_moe_kernel(
            moe_quant_config=method.moe_quant_config, moe_config=method.moe,
            mxfp4_backend=method.mxfp4_backend, experts_cls=method.experts_cls,
            routing_tables=layer._expert_routing_tables(),
        )
        method.moe_kernel.fused_experts.process_weights_after_loading(layer)

    with contextlib.ExitStack() as stack:
        seen = set()
        for module in model.modules():
            method = getattr(module, "quant_method", None)
            if _gptoss_backend(method) == "FLASHINFER_TRTLLM_MXFP4_BF16" and id(method) not in seen:
                seen.add(id(method))
                stack.enter_context(patch.object(method, "supports_pre_processed_weights", True))
                stack.enter_context(patch.object(method, "process_weights_after_loading", rebuild))
        yield


# Patch: post_process_on_meta(model, model_config), on a model built on the meta device for the weight check.
# Why: the keeper's weight table holds tensors after vLLM's post-processing, the meta-built model before it.
#   Post-processing can change a tensor's dtype (DeepSeek V4 Flash: UE8M0 FP8 scales, float8_e8m0fnu -> float32),
#   so the attach loader and the preflight judge a quantized model that differs after the new release's own
#   process_weights_after_loading, run on the meta device (shapes and dtypes only, no data).
# Verified: 0.30.0, 0.31.0 (model_loader/utils.py process_weights_after_loading(model, model_config, target_device)).
def post_process_on_meta(model, model_config):
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    with torch.device("meta"), _gptoss_kernel_state(model, meta=True):
        process_weights_after_loading(model, model_config, torch.device("meta"))
    return model


# Fact (no patch): RUNTIME_BUFFERS, plain tensor attributes a model allocates at construction and rewrites every step.
# Why: the fresh engine allocates them during loading, so they sit in keeper weight memory and in the weight table;
#   bound read-only in an attach engine, the first kernel that writes one faults (DeepSeek V4 Flash's indexer:
#   illegal memory access, measured), and bound read-write they would be shared with the serving release. The attach
#   loader gives them private, zeroed memory instead (one per keeper location, so sharing between layers is kept).
#   DeepseekV4Model.topk_indices_buffer (shared with every attention layer), ._mtp_hidden_buffer (speculative only).
# Verified: 0.30.0 (models/deepseek_v4/nvidia/model.py :1388, :1444), 0.31.0 (:1449, :1508).
RUNTIME_BUFFERS = {"topk_indices_buffer", "_mtp_hidden_buffer"}


# Patch: Mxfp4MoEMethod.process_weights_after_loading (vllm/model_executor/layers/quantization/mxfp4.py), only
#   while rebuild_layer_state runs.
# Why: under weights_already_processed vLLM rebuilds an MXFP4 MoE layer's kernel from in-format tensors
#   (_build_moe_kernel) but allows that only for the FLASHINFER_TRTLLM_MXFP4_MXFP8 backend (Blackwell). On the GH200
#   DeepSeek V4 Flash's experts use MARLIN, whose normal path converts the tensors with a pure function
#   (prepare_moe_mxfp4_layer_for_marlin: tensors in, tensors out, no layer state), swaps them in, then calls the same
#   _build_moe_kernel; the keeper holds the converted tensors, so MARLIN takes the pre-processed path too.
# Verified: 0.30.0, 0.31.0 (the method and _build_moe_kernel are identical in both).
@contextlib.contextmanager
def _marlin_mxfp4_pre_processed():
    try:
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
        from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
        from vllm.model_executor.utils import is_weights_pre_processed
    except ImportError:  # releases without MXFP4 MoE backends: nothing to patch
        yield
        return
    process = Mxfp4MoEMethod.process_weights_after_loading

    def marlin_too(self, layer):
        if is_weights_pre_processed() and self.mxfp4_backend in (Mxfp4MoeBackend.MARLIN, Mxfp4MoeBackend.BATCHED_MARLIN):
            return self._build_moe_kernel(layer)
        return process(self, layer)

    Mxfp4MoEMethod.process_weights_after_loading = marlin_too
    try:
        yield
    finally:
        Mxfp4MoEMethod.process_weights_after_loading = process


# Patch: DeepseekV4Model.finalize_mhc_broadcast_weights (vllm/models/deepseek_v4/nvidia/model.py; instance
#   attribute), a no-op only while rebuild_layer_state runs.
# Why: vLLM runs the model-level post-load hook even under weights_already_processed. DeepSeek V4's sums hc_attn_fn
#   into hc_attn_fn_broadcast in place (a pure tensor transform); bound to read-only keeper memory that write faults
#   (CUDA invalid argument, measured), and the keeper holds the fresh engine's result already. The hook's other
#   step, finalize_mega_moe_weights, acts only with a mega-MoE backend (not on the GH200): asserted off.
# Verified: 0.30.0, 0.31.0 (the method is identical in both).
@contextlib.contextmanager
def _dsv4_broadcast_from_keeper(model):
    inner = getattr(model, "model", None)
    if not hasattr(inner, "finalize_mhc_broadcast_weights"):
        yield
        return
    assert not getattr(inner, "use_mega_moe", False), "DeepSeek V4 mega MoE under pre-processed weights: unverified"
    first = inner.layers[inner.start_layer]
    assert getattr(first, "hc_attn_fn_broadcast", 0) is not None, "hc_attn_fn_broadcast not bound from the keeper"
    inner.finalize_mhc_broadcast_weights = lambda: None
    try:
        yield
    finally:
        del inner.finalize_mhc_broadcast_weights


# Patch: rebuild_layer_state(model, model_config, device), after the loader bound the keeper's tensors.
# Why: some layers keep Python-side state that vLLM's post-processing sets (the FP8 kernel choice, the MoE
#   kernel of an unquantized mixture-of-experts layer). The tensors are post-processed already and read-only,
#   so it is rebuilt under weights_already_processed, as vLLM's IPC loader does. For a quantized model that is
#   vLLM's whole process_weights_after_loading. For an unquantized one only the layers' quant methods run:
#   the attention pass of process_weights_after_loading fills the q/k/v scale buffers in place (attention.py,
#   set_default_quant_scales), which faults on read-only memory (measured).
# Verified: 0.30.0, 0.31.0.
def rebuild_layer_state(model, model_config, device) -> None:
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    quantized = model_config.quantization is not None
    try:
        from vllm.model_executor.utils import weights_already_processed
    except ImportError:
        rebuild_older_state(model, model_config)
        return
    with weights_already_processed(), _marlin_mxfp4_pre_processed(), _dsv4_broadcast_from_keeper(model), _gptoss_kernel_state(model):
        if quantized:
            # The meta pass may have cached float32 FlashInfer sinks. Its normal
            # post-load hook reuses a float32 destination, even if it is meta.
            # Drop that placeholder so the hook casts from the bound source.
            for module in model.modules():
                impl = getattr(module, "impl", None)
                sinks = getattr(impl, "sinks", None)
                if type(impl).__name__ == "FlashInferImpl" and isinstance(sinks, torch.Tensor) and sinks.is_meta:
                    source = impl._sinks_source
                    assert source is not None and source.device == device
                    impl.sinks = None
            process_weights_after_loading(model, model_config, device)
            return
        for module in model.modules():
            method = getattr(module, "quant_method", None)
            if method is not None:
                method.process_weights_after_loading(module)


@contextlib.contextmanager
def compile_turn(start, end, gpu_work=contextlib.nullcontext, finish_profile=lambda: None):
    """Return the startup turn for compilation, including disk-cache reconstruction."""
    import vllm
    import gc
    import inspect
    import sys
    import threading
    from torch._inductor.codecache import PyCodeCache
    from torch._inductor.codegen.triton import TritonScheduling
    from torch._inductor.fx_passes import joint_graph, pad_mm
    from torch._inductor.runtime.benchmarking import benchmarker
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from torch._inductor.select_algorithm import AlgorithmSelectorCache
    from vllm.compilation import decorators
    from vllm.compilation.backends import CompilerManager
    minor = int(vllm.__version__.split(".")[1])
    lazy = threading.local()

    def activate():
        if getattr(lazy, "activate", None) is not None:
            lazy.activate()

    def leaf(f):
        @functools.wraps(f)
        def run(*args, **kwargs):
            activate()
            return f(*args, **kwargs)
        return run

    def deferred(f):
        @functools.wraps(f)
        def run(*args, **kwargs):
            previous = getattr(lazy, "activate", None)
            context = gpu_work() if gpu_work is contextlib.nullcontext else gpu_work(lazy=True)
            with context as acquire:
                lazy.activate = acquire
                try:
                    return f(*args, **kwargs)
                finally:
                    lazy.activate = previous
        return run

    def outside(f):
        @functools.wraps(f)
        def run(*args, **kwargs):
            started = start()
            try:
                return f(*args, **kwargs)
            finally:
                if started:
                    end()
        return run

    def inside(f):
        @functools.wraps(f)
        def run(*args, **kwargs):
            activate()
            with gpu_work():
                return f(*args, **kwargs)
        return run

    with contextlib.ExitStack() as hooks:
        def patch(owner, name, replacement):
            original = vars(owner).get(name)
            setattr(owner, name, replacement)
            if original is None:
                hooks.callback(delattr, owner, name)
            else:
                hooks.callback(setattr, owner, name, original)

        for name in ("benchmark_in_current_process", "benchmark_in_sub_process"):
            original = inspect.getattr_static(AlgorithmSelectorCache, name)
            patch(AlgorithmSelectorCache, name, classmethod(inside(original.__func__)))
        def module_args(mod):
            if hasattr(mod, "get_args") and not getattr(mod.get_args, "_veer_leaf", False):
                wrapped = leaf(mod.get_args)
                wrapped._veer_leaf = True
                patch(mod, "get_args", wrapped)
            return mod

        benchmark_module = TritonScheduling.benchmark_codegened_module

        @functools.wraps(benchmark_module)
        def benchmark_codegened_module(self, mod, *args, **kwargs):
            return benchmark_module(self, module_args(mod), *args, **kwargs)

        patch(TritonScheduling, "benchmark_codegened_module", deferred(benchmark_codegened_module))
        patch(TritonScheduling, "benchmark_combo_kernel", deferred(TritonScheduling.benchmark_combo_kernel))
        patch(TritonScheduling, "generate_combo_kernel_code",
              outside(TritonScheduling.generate_combo_kernel_code))
        original_load = inspect.getattr_static(PyCodeCache, "load")

        @functools.wraps(original_load.__func__)
        def load(*args, **kwargs):
            return module_args(original_load.__func__(*args, **kwargs))

        patch(PyCodeCache, "load", classmethod(outside(load)))
        patch(CachingAutotuner, "precompile", outside(CachingAutotuner.precompile))
        if hasattr(CachingAutotuner, "_coordinate_descent_tuning"):
            patch(CachingAutotuner, "_coordinate_descent_tuning",
                  outside(CachingAutotuner._coordinate_descent_tuning))
        else:
            from torch._inductor.runtime.hints import HeuristicType
            coordesc = CachingAutotuner.coordinate_descent_tuning
            released_coordesc = outside(coordesc)

            @functools.wraps(coordesc)
            def coordinate_descent_tuning(self, *args, **kwargs):
                if self.heuristic_type in (HeuristicType.TEMPLATE, HeuristicType.USER_AUTOTUNE):
                    return coordesc(self, *args, **kwargs)
                return released_coordesc(self, *args, **kwargs)

            patch(CachingAutotuner, "coordinate_descent_tuning", coordinate_descent_tuning)
        patch(joint_graph, "constant_fold_uniform_value", inside(joint_graph.constant_fold_uniform_value))
        name = "_should_pad" if hasattr(pad_mm, "_should_pad") else "_should_pad_bench"
        patch(pad_mm, name, deferred(getattr(pad_mm, name)))
        for name in ("randn", "randn_like"):
            patch(torch, name, leaf(getattr(torch, name)))
        for owner in (torch.cuda, getattr(torch, "accelerator", None)):
            if owner is not None and hasattr(owner, "empty_cache"):
                patch(owner, "empty_cache", leaf(owner.empty_cache))
        for name in ("run", "clone_args", "benchmark_all_configs", "bench"):
            patch(CachingAutotuner, name, inside(getattr(CachingAutotuner, name)))
        for name in ("benchmark", "triton_do_bench", "benchmark_gpu", "benchmark_gpu_with_cuda_graph"):
            if hasattr(benchmarker, name):
                patch(benchmarker, name, inside(getattr(benchmarker, name)))

        original_collect = gc.collect

        def collect(*args, **kwargs):
            caller = sys._getframe(1)
            profile_tail = (caller.f_code.co_name == "profile_run" and
                            caller.f_globals.get("__name__") in (
                                "vllm.v1.worker.gpu_model_runner", "vllm.v1.worker.gpu.model_runner"))
            del caller
            if profile_tail:
                finish_profile()
            return original_collect(*args, **kwargs)

        patch(gc, "collect", collect)

        patch(CompilerManager, "compile", outside(CompilerManager.compile))
        if minor >= 13:
            from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper as Wrapper
            patch(Wrapper, "aot_compile", outside(Wrapper.aot_compile))
        if 13 <= minor <= 14:
            from torch._dynamo.aot_compile import AOTCompiledFunction
            patch(AOTCompiledFunction, "save_compiled_function", outside(AOTCompiledFunction.save_compiled_function))
            patch(torch.compiler, "load_compiled_function", outside(torch.compiler.load_compiled_function))
            patch(decorators, "_verify_source_unchanged", outside(decorators._verify_source_unchanged))
        if minor >= 22:
            original_monitor = decorators.monitor_torch_compile

            @contextlib.contextmanager
            def monitor(config, *args, **kwargs):
                started = start() if not args and "message" not in kwargs else False
                try:
                    with original_monitor(config, *args, **kwargs):
                        yield
                finally:
                    if started:
                        end()

            patch(decorators, "monitor_torch_compile", monitor)
        if minor >= 26:
            from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import LLBf16Gemm
            patch(LLBf16Gemm, "warmup", outside(LLBf16Gemm.warmup))
            patch(LLBf16Gemm, "compile", outside(LLBf16Gemm.compile))
        yield


# kernel_warmup's GPU work, step by step (F5): the module-level warm-ups it calls, each wrapped in its own turn while it
# runs (minimax_m3_msa_warmup from its own module, imported inside), and model_runner._dummy_run (already gated). The
# rest of the names it references are host-side (config, logging, capability checks); any other name means a release
# whose kernel_warmup is not verified, and it then runs as one turn. Verified: 0.28.0, 0.29.0, 0.30.0, 0.31.0
# (__code__.co_names; 0.28.0/0.29.0 add the imported module-level warm-ups deepseek_v4_mhc_warmup, fa4_cutedsl_warmup,
# sparse_mla_triton_warmup and, 0.28.0 only, warm_v1_block_table_kernels (V1 runner: one turn anyway)).
KERNEL_WARMUP_STEPS = {"qwen_triton_warmup", "qwen_vl_triton_warmup", "mamba_triton_warmup", "kimi_k3_triton_warmup",
                       "watermark_sample_warmup", "qwen4_exp_qsa_triton_warmup", "_warmup_bf16x3_router_gemm",
                       "_warmup_ll_bf16_router_gemm", "_warmup_gemm_rs_ar", "_warmup_kimi_k3_gemm_rs_ar",
                       "cutedsl_warmup", "flashinfer_sparse_mla_decode_autotune_warmup",
                       "deepseek_v4_sparse_mla_attention_warmup", "deep_gemm_warmup", "b12x_warmup",
                       "flashinfer_autotune", "minimax_m3_msa_warmup", "_dummy_run",
                       "deepseek_v4_mhc_warmup", "fa4_cutedsl_warmup", "sparse_mla_triton_warmup",
                       "warm_v1_block_table_kernels"}
KERNEL_WARMUP_HOST = {"scheduler_config", "time", "VLLM_USE_DEEP_GEMM", "Exception",
                      "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", "VLLM_DEEP_GEMM_WARMUP", "all",
                      "attn_groups", "compilation_config", "cudagraph_capture_sizes", "current_platform",
                      "enable_cutedsl_warmup", "enable_flashinfer_autotune", "enable_jit_warmup", "envs", "exception",
                      "flashinfer_pcie_ipc_all_reduce", "get_model", "getattr", "has_device_capability",
                      "has_flashinfer", "info", "info_once", "is_deep_gemm_supported", "is_device_capability_family",
                      "is_pooling_model", "jit_warmup_registry", "kernel_config", "kv_cache_config", "list", "logger",
                      "max_num_batched_tokens", "model_config", "model_runner", "num_blocks", "perf_counter",
                      "scheduler_config", "time", "use_v2_model_runner", "vllm.distributed.device_communicators",
                      "vllm.model_executor.warmup.minimax_m3_msa_warmup", "vllm_config", "warmup",
                      "warmup_flashinfer_pcie_ipc_allreduce"}


# Patch: gate_startup(model_runner, turn), in an attaching release whose router grants GPU turns (upgrade.Gate).
# Why: the start-up's GPU work runs only in turns, each a context `turn(what)` that asks the router for the GPUs
#   and gives them back. Wrapped: model_runner.profile_run (instance attribute; only the run: the rest of
#   determine_available_memory, loading compiled code and measuring memory, is CPU work that took 2.3 of the
#   2.4 s it held the GPUs when the whole call was a turn), vllm.v1.worker.gpu_worker.kernel_warmup and .warmup_kernels (module globals,
#   one turn each; kernel_warmup's JIT step, model_runner.jit_warmup_registry.warmup() under
#   kernel_config.enable_jit_warmup, runs before its turn, outside it), model_runner._dummy_run (instance attribute, one turn per call; the compile-size warm-ups
#   and the V1 runner's sampler warm-up) and CudaGraphManager.capture (V2 runner: one turn per batch
#   descriptor, its warm-up run and its capture; the descriptor's warm-up call create_forward_fn(desc,
#   warmup=True) starts it). Nested turns are one turn (`turn` handles that).
# Verified: 0.30.0, 0.31.0 (gpu_worker.compile_or_warm_up_model and cudagraph_utils.CudaGraphManager.capture).
def gate_startup(model_runner, turn) -> None:
    import vllm.v1.worker.gpu_worker as gw
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    def gated(f, what):
        def run(*args, **kwargs):
            with turn(what):
                return f(*args, **kwargs)
        return run

    kernel_warmup = gw.kernel_warmup

    def in_steps(worker, *args, **kwargs):
        """kernel_warmup with a turn per sub-warm-up (one 3.3-s turn on DeepSeek V4), its
        own code between them outside turns; one whole turn where that is not known to be safe (logged)."""
        import vllm.envs as envs
        import vllm.model_executor.warmup.kernel_warmup as kw

        unknown = set(kernel_warmup.__code__.co_names) - KERNEL_WARMUP_STEPS - KERNEL_WARMUP_HOST
        why = (f"kernel_warmup references {sorted(unknown)}" if unknown else
               "the V1 runner's KV-block zeroer" if not worker.use_v2_model_runner else
               "FlashInfer PCIe IPC all-reduce warm-up" if getattr(envs, "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", False)
               else None)  # the flag is 0.30+; 0.28/0.29 have no such warm-up
        if why:
            print(f"veer: kernel_warmup as one turn: {why}", flush=True)
            with turn("kernel_warmup"):
                return kernel_warmup(worker, *args, **kwargs)
        with contextlib.ExitStack() as restore:
            steps = [(kw, n) for n in sorted(KERNEL_WARMUP_STEPS) if hasattr(kw, n)]
            if "minimax_m3_msa_warmup" in kernel_warmup.__code__.co_names:
                import vllm.model_executor.warmup.minimax_m3_msa_warmup as mm
                steps.append((mm, "minimax_m3_msa_warmup"))
            for module, name in steps:
                f = getattr(module, name)
                restore.callback(setattr, module, name, f)
                setattr(module, name, gated(f, f"kernel_warmup {name}"))
            return kernel_warmup(worker, *args, **kwargs)

    def split_kernel_warmup(worker, *args, **kwargs):
        # The JIT kernel warmup (jit_warmup_registry.warmup(), the first step of kernel_warmup) prepares each JIT
        # kernel (TileLang, Triton) once: mostly CPU work, 7.7 s of DeepSeek V4 Flash's 11 s turn (measured), with
        # small rank-local launches. It runs outside the turn; the rest runs in turns (in_steps), with it off.
        config, registry = worker.vllm_config.kernel_config, getattr(worker.model_runner, "jit_warmup_registry", None)
        if not (config.enable_jit_warmup and registry is not None):
            return in_steps(worker, *args, **kwargs)
        registry.warmup()
        config.enable_jit_warmup = False
        try:
            return in_steps(worker, *args, **kwargs)
        finally:
            config.enable_jit_warmup = True

    gw.kernel_warmup, gw.warmup_kernels = split_kernel_warmup, gated(gw.warmup_kernels, "warmup_kernels")
    model_runner._dummy_run = gated(model_runner._dummy_run, "dummy_run")
    model_runner.profile_run = gated(model_runner.profile_run, "profile_run")
    capture = CudaGraphManager.capture

    def capture_in_turns(self, create_forward_fn, *args, **kwargs):
        # Two turns per batch descriptor, its warm-up run and its capture : one turn for
        # both took ~0.38 s on DeepSeek V4 Flash, over every stream's 0.28-s gap bound. A turn ends only outside
        # torch.cuda.graph: at create_forward_fn(desc, warmup=False) (FULL and breakable PIECEWISE: vLLM prepares the
        # capture's inputs outside the graph) or just before forward_fn(PIECEWISE) (piecewise capture happens inside
        # that call, per piece).
        with contextlib.ExitStack() as one:
            def swap(name):
                one.close()
                one.enter_context(turn(name))

            def per_desc(desc, warmup=True):
                name = f"graph {desc.cg_mode.name} {desc.num_tokens}"
                swap(f"{name} {'warmup' if warmup else 'capture'}")
                forward_fn = create_forward_fn(desc, warmup=warmup)
                if not warmup:
                    return forward_fn

                def run(mode, *a, **k):
                    if getattr(mode, "name", mode) != "NONE":  # the warm-up returned: the capture gets its own turn
                        swap(f"{name} capture")
                    return forward_fn(mode, *a, **k)
                return run
            return capture(self, per_desc, *args, **kwargs)

    CudaGraphManager.capture = capture_in_turns


def apply() -> None:
    from veer.rpc import collective
    EngineCore.veer_rpc = collective
    EngineCore.veer_yield = veer_yield
    EngineCore.veer_freeze = veer_freeze
    EngineCore.veer_unfreeze = veer_unfreeze
    EngineCore.veer_inject = veer_inject
    EngineCore.veer_unpin = veer_unpin
    EngineCore.veer_pin_all = veer_pin_all
    EngineCore.veer_unpin_all = veer_unpin_all
    EngineCore.veer_reset_adoption = veer_reset_adoption
    Scheduler.add_request = _veer_add_request


def attention_defaults() -> dict:
    from vllm.model_executor.layers.attention.attention import set_default_quant_scales
    with torch.device("cpu"):
        holder = torch.nn.Module()
        set_default_quant_scales(holder, register_buffer=True)
    return {**holder._buffers, **{k: v for k, v in vars(holder).items() if isinstance(v, torch.Tensor)}}


def kv_geometry(model) -> list:
    return [(m.num_kv_heads, m.head_size) for m in model.modules()
            if hasattr(m, "attn_backend") and hasattr(m, "kv_cache_dtype")]


def kv_scale_metadata(model, caches) -> dict:
    by_ptr = {}
    for m in model.modules():
        if not hasattr(m, "attn_backend") or not hasattr(m, "kv_cache_dtype"):
            continue
        cache = m.kv_cache
        if isinstance(cache, (list, tuple)):
            cache = cache[0]
        if isinstance(cache, torch.Tensor) and cache.numel():
            by_ptr[cache.data_ptr()] = m
    if not caches or caches[0].dtype not in (torch.uint8, torch.float8_e4m3fn, torch.float8_e5m2):
        return {}
    if not by_ptr:  # no layer keeps per-tensor KV scales: DeepSeek V4's fp8_ds_mla pages carry their UE8M0 scales inside
        return {}
    missing = [i for i, t in enumerate(caches) if t.data_ptr() not in by_ptr]
    assert not missing, f"{len(missing)} FP8 KV caches belong to no attention layer with KV scales (e.g. index {missing[0]})"
    layers = [by_ptr[t.data_ptr()] for t in caches]
    scales = [[getattr(m, f"_{k}_scale").detach().float().cpu().flatten().tolist() for k in ("k", "v")] for m in layers]
    scales = [[x[0] if len(x) == 1 else x for x in row] for row in scales]
    result = {"scales": scales}
    if caches[0].dtype == torch.uint8:
        formats = {"fp8": "float8_e4m3fn", "fp8_e4m3": "float8_e4m3fn", "fp8_e5m2": "float8_e5m2"}
        result["fp8_format"] = formats[layers[0].kv_cache_dtype]
    return result


def veer_reset_adoption(self) -> bool:
    pool = _pool(self)
    for groups, _ in self.scheduler.__dict__.pop("_veer_adopt", {}).values():
        pool.free_blocks([b for group in groups for b in group if not b.is_null])
    veer_unpin(self, list(self.__dict__.get("_veer_pins", {})))
    veer_unpin_all(self)
    assert self.reset_prefix_cache(), "cannot clear failed adoption for replay"
    return True


def weight_state(model) -> dict:
    out = {}
    for name, m in model.named_modules():
        method = getattr(m, "quant_method", None)
        if _gptoss_backend(method):
            out[name] = {"method": type(method).__name__, "backend": _gptoss_backend(method)}
        if method is not None and type(method).__name__ in ("Fp8LinearMethod", "Fp8MoEMethod"):
            out[name] = {"method": type(method).__name__,
                         "linear": type(getattr(method, "fp8_linear", None)).__name__,
                         "moe": str(getattr(method, "fp8_backend", None)),
                         "block": getattr(method, "weight_block_size", None)}
    return out


def rebuild_older_state(model, model_config) -> None:
    """The older Triton FP8 path needs kernel objects, never a second weight conversion."""
    import inspect
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod, Fp8MoEMethod, make_fp8_moe_kernel
    from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    try:
        from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod, make_mxfp4_moe_kernel
    except ImportError:
        Mxfp4MoEMethod = make_mxfp4_moe_kernel = None

    for m in model.modules():
        method = getattr(m, "quant_method", None)
        if isinstance(method, Fp8LinearMethod):
            kernel = type(method.fp8_linear).__name__
            assert method.block_quant and kernel in {"TritonFp8BlockScaledMMKernel"} | DEEPGEMM_LINEAR, \
                f"older FP8 attach requires the verified Triton or DeepGEMM block-scaled linear kernel; selected {kernel}"
            m.input_scale = None
        elif Mxfp4MoEMethod is not None and isinstance(method, Mxfp4MoEMethod):
            # The keeper holds Marlin's repacked experts. Build the kernel over them as 0.28/0.29's _setup_kernel does
            # after repacking (quant config, make_mxfp4_moe_kernel, fused_experts.process_weights_after_loading;
            # 0.30's _build_moe_kernel). Verified: 0.28.0, 0.29.0 (quantization/mxfp4.py Mxfp4MoEMethod._setup_kernel).
            backend = getattr(method.mxfp4_backend, "name", str(method.mxfp4_backend))
            assert backend in ("MARLIN", "BATCHED_MARLIN"), f"older MXFP4 attach is verified for Marlin only; selected {backend}"
            method.moe_quant_config = method.get_fused_moe_quant_config(m)
            if method.moe_quant_config is not None and method.experts_cls is not None:
                method.moe_kernel = make_mxfp4_moe_kernel(moe_quant_config=method.moe_quant_config, moe_config=method.moe,
                                                          mxfp4_backend=method.mxfp4_backend, experts_cls=method.experts_cls,
                                                          routing_tables=m._expert_routing_tables())
                method.moe_kernel.fused_experts.process_weights_after_loading(m)
        elif isinstance(method, Fp8MoEMethod):
            assert method.block_quant and method.fp8_backend.name in ("TRITON", "BATCHED_TRITON"), \
                "older FP8 attach requires the verified Triton MoE weight format"
            method.moe_quant_config = method.get_fused_moe_quant_config(m)
            kwargs = dict(moe_quant_config=method.moe_quant_config, moe_config=method.moe,
                          fp8_backend=method.fp8_backend, experts_cls=method.experts_cls,
                          routing_tables=m._expert_routing_tables())
            if "layer" in inspect.signature(make_fp8_moe_kernel).parameters:
                kwargs["layer"] = m
            method.moe_kernel = make_fp8_moe_kernel(**kwargs)
        elif isinstance(method, BaseKVCacheMethod):
            for leaf in ("q_scale", "k_scale", "v_scale", "prob_scale"):
                if hasattr(m, leaf):
                    delattr(m, leaf)
        elif method is not None and not isinstance(method, (UnquantizedLinearMethod, UnquantizedEmbeddingMethod)):
            raise ValueError(f"unverified older weight-image method {type(method).__name__}")
        if hasattr(m, "attn_backend") and hasattr(m, "kv_cache_dtype"):
            m.impl.process_weights_after_loading(model_config.dtype)
            for leaf in ("_q_scale", "_k_scale", "_v_scale", "_prob_scale"):
                scale = getattr(m, leaf)
                if m.kv_cache_dtype in ("auto", "bfloat16", "float16"):
                    scale = torch.ones_like(scale)
                    setattr(m, leaf, scale)
                assert scale.numel() == 1, "older attention image requires scalar scales"
                setattr(m, leaf + "_float", scale.item())
                if hasattr(m, leaf + "_cpu"):
                    setattr(m, leaf + "_cpu", scale.detach().cpu().clone())
            m.calculate_kv_scales = False


# Grouped KV pages (veer/kvxlate/grouped.py) are moved as opaque bytes, which is sound only where a page means the
# same in both releases. This names the page formats verified to: DeepSeek V4's fp8_ds_mla pages (per block, 576-byte
# entries of 448 FP8 NoPE + 128 BF16 RoPE, then 8 UE8M0 scale bytes per token, then padding; models/deepseek_v4
# attention.py state_content_bytes=584, common/ops/cache_utils.py), with its indexer and compressor-state pages.
# Verified: 0.28.0, 0.29.0, 0.30.0, 0.31.0. Anything else gets None, and grouped translation is refused.
def kv_page_format(model, cache_config) -> str | None:
    arch = type(model).__name__
    if arch.startswith("DeepseekV4") and cache_config.cache_dtype == "fp8_ds_mla":
        return "deepseek_v4/fp8_ds_mla"
    return None


# Patch-free use of vLLM internals: predict_kv_pages(config) for the preflight.
# Why: a grouped KV change (DeepSeek V4, 0.28 -> 0.29) is decided by where each page sits in a block, which only vLLM's
#   own grouping and placement code knows: every attention layer's get_kv_cache_spec, the layout the engine core
#   resolves (0.29+: get_supported_kv_cache_layouts over get_current_attn_backends, resolve_kv_cache_layout,
#   record_kv_cache_layout; 0.28 has none), and kv_cache_utils.get_kv_cache_configs. KVCacheTensor differs:
#   0.28 `shared_by`/`offset`/`block_stride` (packed: every page of block b at offset + b * block_stride),
#   0.29+ `layers`/`offset`/`layer_stride`/`block_stride` (layer l at offset + l * layer_stride + b * block_stride).
#   Run on the meta-built model, in the new release's env, with the experiment's num_gpu_blocks_override.
# Verified: 0.28.0, 0.29.0, 0.30.0 (the recorded KV layout in tests/data reproduces 0.30's measured 1,002,240-byte DeepSeek V4 block).
def predict_kv_pages(config) -> dict | None:
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.core import kv_cache_utils

    specs = {n: s for n, l in get_layers_from_vllm_config(config, AttentionLayerBase).items()
             if (s := l.get_kv_cache_spec(config)) is not None}
    try:
        from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
        from vllm.v1.attention.backends.utils import (get_supported_kv_cache_layouts, record_kv_cache_layout,
                                                      resolve_kv_cache_layout)
    except ImportError:  # 0.28: no layout resolution
        pass
    else:
        if config.cache_config.kv_cache_layout is None:
            supported = [x.name for x in get_supported_kv_cache_layouts(get_current_attn_backends(config))]
            record_kv_cache_layout(config.cache_config, resolve_kv_cache_layout(config, [supported], specs.values()).name)
    kvc = kv_cache_utils.get_kv_cache_configs(config, [specs], [1 << 50])[0]
    if len(kvc.kv_cache_groups) < 2:
        return None
    pages, sizes = {}, set()
    for g in kvc.kv_cache_groups:
        for n in g.layer_names:
            spec = g.kv_cache_spec.kv_cache_specs[n] if hasattr(g.kv_cache_spec, "kv_cache_specs") else g.kv_cache_spec
            pages[n] = {"alloc": 0, "page": spec.page_size_bytes}
    for t in kvc.kv_cache_tensors:
        sizes.add(t.size)
        if hasattr(t, "layers"):
            for l, n in enumerate(t.layers):
                pages[n].update(offset=t.offset + l * t.layer_stride, block_stride=t.block_stride)
        else:
            assert t.block_stride > 0, "0.28 grouped KV prediction needs the packed layout"
            for n in t.shared_by:
                pages[n].update(offset=t.offset, block_stride=t.block_stride)
    assert len(sizes) == 1, f"grouped KV prediction needs one backing allocation, got sizes {sorted(sizes)}"
    return {"num_blocks": kvc.num_blocks, "groups": [list(g.layer_names) for g in kvc.kv_cache_groups],
            "pages": pages, "allocation_bytes": sizes.pop()}


def kv_virtual_bytes(runner, num_blocks: int) -> int:
    return num_blocks * sum(spec.page_size_bytes for spec in runner.get_kv_cache_spec().values())


# FP8 block-scaled linear kernels whose post-processing only replaces the weight and its scale (DeepGEMM's layout), so
# an attaching release before 0.30 binds the keeper's processed tensors and skips it. Verified: 0.28.0, 0.29.0
# (scaled_mm/flashinfer.py FlashInferFp8DeepGEMMDynamicBlockScaledKernel -> scaled_mm/deep_gemm.py
# DeepGemmFp8BlockScaledMMKernel.process_weights_after_loading: replace_parameter of weight and scale only).
DEEPGEMM_LINEAR = {"FlashInferFp8DeepGEMMDynamicBlockScaledKernel", "DeepGemmFp8BlockScaledMMKernel"}


def older_weight_reasons(model, version):
    if int(version.split(".")[1]) >= 30:
        for module in model.modules():
            backend = _gptoss_backend(getattr(module, "quant_method", None))
            if backend and (version not in ("0.30.0", "0.31.0") or backend != "FLASHINFER_TRTLLM_MXFP4_BF16"):
                return [f"GPT-OSS MXFP4 weight attachment unsupported for {version} / {backend}; "
                        "use flashinfer_trtllm on both releases"]
        return []
    linear = {"TritonFp8BlockScaledMMKernel"} | DEEPGEMM_LINEAR
    return [f"older FP8 attach requires Triton or DeepGEMM; {name}: selected {state['linear']} / {state['moe']}"
            for name,state in weight_state(model).items()
            if (state["method"] == "Fp8LinearMethod" and state["linear"] not in linear)
            or (state["method"] == "Fp8MoEMethod" and state["moe"].split(".")[-1] not in ("TRITON","BATCHED_TRITON"))]
