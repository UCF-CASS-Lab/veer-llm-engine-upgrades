"""VeerWorker: vLLM's GPU worker with weights and KV cache in keeper memory (selected via `worker_cls`).

The role comes from the environment the router sets per engine:
- VEER_ROLE=fresh: weights and KV are allocated in keeper memory; the weight table and KV descriptor
  are published to the keeper.
- VEER_ROLE=attach: the KV range is reserved on scratch (vLLM's zero-fill and warm-up land there) and
  `veer_activate` later remaps it to the live KV; weights are bound by the "veer" loader.
- VEER_ROLE=attach-translate: weights bound; own KV allocations start unbacked on scratch, then
  receive translated blocks in waves after the old engine freezes and drops its imports.
- VEER_ROLE=attach-weights: weights bound as in attach, KV allocated fresh in the keeper (the old KV
  layout did not fit this release); continuations then recompute their KV.
VEER_KV_CHUNK sets the KV chunk size in bytes (default 64 MiB). VEER_GATE (the router's URL, attach role)
makes the start-up's GPU work run in turns the router grants (upgrade.Gate).
Methods named veer_* are called through `collective_rpc`.
"""

import contextlib
import json
import os
import threading
import time
import urllib.request
from contextlib import nullcontext

import torch
from vllm.v1.worker.gpu_worker import Worker

from veer import vllm_adapter, vmm
from veer.client import Keeper, KeeperPool, Mapping, tensor_at
from veer.driver import phase
from veer.vllm_adapter import kv

KV_CHUNK = int(os.environ.get("VEER_KV_CHUNK", 64 << 20))
GATE = os.environ.get("VEER_GATE")
# Restart-and-KV-checkpointing baseline (upgrade.ckpt): path prefix of a host-DRAM copy of the KV pool, one shared-memory
# file per rank and allocation, pinned at start-up so the copies run at the host link's speed.
KV_CKPT = os.environ.get("VEER_KV_CKPT")
_in_turn = False


def _compile_callback_handler():
    """Older torch builds without paired, removable callbacks keep the original turn behavior."""
    try:
        from torch._dynamo.callback import callback_handler
    except ImportError:
        return None
    methods = ("register_start_callback", "register_end_callback", "remove_start_callback", "remove_end_callback")
    return callback_handler if all(callable(getattr(callback_handler, name, None)) for name in methods) else None


def _gate(op: str, what: str) -> None:
    req = urllib.request.Request(f"{GATE}/gate/{op}", json.dumps({"what": what, "rank": os.getpid()}).encode(), method="POST")
    with urllib.request.urlopen(req, timeout=None) as resp:
        assert resp.status == 200, f"gate {op}: HTTP {resp.status}"


@contextlib.contextmanager
def turn(what: str):
    """One GPU turn of the start-up: block until the router granted the GPUs (every rank asked and the serving
    release stopped at a step boundary), run, wait for this rank's kernels, give them back. A turn inside a
    turn is part of it, including while compilation has returned the GPUs. Dynamo's outermost compile
    gives the turn back; AOT compilation uses the release shim's explicit hook. A returning compiler
    rejoins immediately if another rank still holds the turn; otherwise unfinished ranks ask together.
    Without a gate (or after the warm-up) it does nothing."""
    global _in_turn
    if not GATE or _in_turn:
        yield
        return
    handler = _compile_callback_handler()
    owner, held = threading.get_ident(), False
    finished = False
    compilers = {"jit": [], "aot": []}
    scopes = []
    jit_callbacks = []
    state = threading.RLock()

    def begin(kind):
        nonlocal held
        with state:
            if threading.get_ident() != owner or not _in_turn or finished:
                return False
            if held:
                torch.cuda.synchronize()
                _gate("yield", what)
                held = False
            for scope in scopes:
                if scope[0] == "lazy_gpu":
                    scope[1][0] = False
            scope = (kind, object())
            compilers[kind].append(scope)
            scopes.append(scope)
            return True

    def restore_scope():
        """The innermost live scope owns the CPU/GPU boundary, also after a foreign end."""
        nonlocal held
        if finished:
            return
        needs_gpu = (not scopes or scopes[-1][0] == "gpu" or
                     (scopes[-1][0] == "lazy_gpu" and scopes[-1][1][0]))
        if needs_gpu and not held:
            _gate("resume", what)
            held = True
        elif not needs_gpu and held:
            torch.cuda.synchronize()
            _gate("yield", what)
            held = False

    def end(kind):
        with state:
            if not _in_turn or not compilers[kind]:
                return
            scopes.remove(compilers[kind].pop())
            restore_scope()

    @contextlib.contextmanager
    def gpu_work(*, lazy=False):
        """Rejoin this rank's turn, optionally waiting for the first GPU leaf."""
        nonlocal held
        with state:
            accepted = threading.get_ident() == owner and _in_turn and not finished
            if accepted:
                if not lazy and not held:
                    _gate("resume", what)
                    held = True
                scope = ("lazy_gpu", [held], object()) if lazy else ("gpu", object())
                scopes.append(scope)

        def activate():
            with state:
                if (accepted and not finished and threading.get_ident() == owner and
                        scopes[-1] is scope):
                    scope[1][0] = True
                    restore_scope()

        try:
            yield activate if lazy else None
        finally:
            with state:
                if accepted:
                    scopes.remove(scope)
                    restore_scope()

    def finish_profile():
        nonlocal held, finished
        with state:
            if what != "profile_run" or threading.get_ident() != owner or finished:
                return
            if held:
                torch.cuda.synchronize()
            _gate("done", what)
            held, finished = False, True

    def compile_start(args=None):
        with state:
            cpu = args is None or args.callback_trigger.name == "DYNAMO"
            jit_callbacks.append(begin("jit") if cpu else False)

    def compile_end(args=None):
        with state:
            if jit_callbacks and jit_callbacks.pop():
                end("jit")

    with contextlib.ExitStack() as callbacks:
        callbacks.enter_context(vllm_adapter.shim.compile_turn(
            lambda: begin("aot"), lambda: end("aot"), gpu_work, finish_profile))
        if handler is not None:
            install = handler.install_callbacks
            previous = vars(handler).get("install_callbacks")

            @contextlib.contextmanager
            def install_callbacks(trigger, compile_id):
                with nullcontext() if trigger.name == "DYNAMO" else gpu_work():
                    with install(trigger, compile_id):
                        yield

            handler.install_callbacks = install_callbacks
            if previous is None:
                callbacks.callback(delattr, handler, "install_callbacks")
            else:
                callbacks.callback(setattr, handler, "install_callbacks", previous)
            handler.register_start_callback(compile_start)
            callbacks.callback(handler.remove_start_callback, compile_start)
            handler.register_end_callback(compile_end)
            callbacks.callback(handler.remove_end_callback, compile_end)
        _gate("want", what)
        _in_turn = held = True
        try:
            yield
        finally:
            try:
                with state:
                    if held:
                        torch.cuda.synchronize()
                    _in_turn = False
                    if not finished:
                        _gate("done", what)
            finally:
                _in_turn = False


class VeerWorker(Worker):
    role = os.environ.get("VEER_ROLE", "fresh")
    weights_role = "fresh" if role == "fresh" else "attach"  # attach and attach-weights bind old weights
    kv_role = role if role in ("attach", "attach-translate") else "fresh"  # attach-weights allocates fresh KV
    keeper: Keeper | None = None

    def execute_model(self, *args, **kwargs):
        assert not getattr(self, "xlate_forward_guard", False), "forward before remap injection"
        return super().execute_model(*args, **kwargs)

    def execute_dummy_batch(self, *args, **kwargs):
        assert not getattr(self, "xlate_forward_guard", False), "dummy forward before remap injection"
        return super().execute_dummy_batch(*args, **kwargs)

    def _keeper(self) -> Keeper:
        if self.keeper is None:
            self.keeper, self.pools = Keeper(torch.cuda.current_device()), {}
        return self.keeper

    def _pool(self, tag: str, role: str, chunk: int | None = None, scratch_sizes: set[int] | None = None) -> KeeperPool:
        self.pools[tag] = KeeperPool(self._keeper(), tag, role, chunk, scratch_sizes)
        return self.pools[tag]

    def _maybe_get_memory_pool_context(self, tag: str):
        if tag == "weights":
            return self._pool("weights", "fresh") if self.weights_role == "fresh" else nullcontext()
        if tag == "kv_cache":
            return self._pool("kv_cache", self.kv_role, KV_CHUNK, self.kv_sizes)
        raise ValueError(f"unexpected memory pool tag {tag!r}")

    def load_model(self, *args, **kwargs) -> None:
        phase("load_start", role=self.role)
        super().load_model(*args, **kwargs)
        phase("load_done")
        if self.weights_role == "fresh":
            torch.cuda.empty_cache()
            released = self.pools["weights"].release_unused()  # segments PyTorch caches but nothing uses
            table, outside = kv.weight_table(self.model_runner.get_model(), self.pools["weights"].records)
            assert not outside, f"GPU tensors outside keeper memory after load: {outside[:10]}"
            import vllm
            self.keeper.call("put", key="weight_image_version", value=vllm.__version__)
            self.keeper.call("put", key="weight_table", value=table)
            self.keeper.call("put", key="weight_state", value=vllm_adapter.shim.weight_state(self.model_runner.get_model()))
            held = sum(r[1] for r in self.pools["weights"].records)
            phase("weight_table_published", tensors=len(table), keeper_bytes=held, released_unused=released)

    def determine_available_memory(self) -> int:
        """Attach role: until activation the KV range is backed by one scratch chunk, and the live KV
        already exists in the keeper, so vLLM's profile of free memory says nothing about the KV it can
        hold. Report at least the keeper's KV size; the block count itself is pinned by
        num_gpu_blocks_override. This replaces the startup-check bypass Dynamo patches in."""
        if self.role in ("attach", "attach-translate"):  # the keeper fixes the KV size: no need to measure the graphs' memory
            vllm_adapter.shim.skip_graph_memory_profile(self.model_runner)
        if GATE:  # from here on, the start-up's GPU work runs in turns
            vllm_adapter.shim.gate_startup(self.model_runner, turn)
        available = super().determine_available_memory()
        if self.role in ("attach", "attach-translate"):
            live = self._keeper().call("get", key="pool/kv_cache")["value"]
            target = vllm_adapter.shim.kv_virtual_bytes(self.model_runner, self.cache_config.num_gpu_blocks_override) if self.role == "attach-translate" else 0
            return max(available, target, sum(rec[1] for rec in live))
        if self.role == "attach-weights":
            # Weights live in the keeper, outside vLLM's view, and this engine runs with a token
            # gpu_memory_utilization: KV may use what is free now, less vLLM's own non-KV need
            # (utilization x total - its estimate), so activations and graphs still fit.
            free, total = torch.cuda.mem_get_info()
            return free - (self.cache_config.gpu_memory_utilization * total - available)
        return available

    def initialize_from_config(self, kv_cache_config) -> None:
        # The KV tensors' sizes, rounded like KeeperPool rounds a malloc: releases before 0.29 also allocate
        # block tables etc. inside the kv_cache pool, and only real KV may alias scratch in the attach role.
        g = vmm.granularity(torch.cuda.current_device())
        unit = -(-KV_CHUNK // g) * g
        self.kv_sizes = {-(-t.size // unit) * unit for t in kv_cache_config.kv_cache_tensors}
        phase("kv_init_start")
        with vllm_adapter.shim.kv_allocation(self):
            super().initialize_from_config(kv_cache_config)
        desc = kv.kv_descriptor(self.model_runner.kv_caches, self.pools["kv_cache"].records,
                                self.cache_config.block_size, kv_cache_config.num_blocks,
                                kv.kv_semantics(self.model_runner.get_model(), self.cache_config))
        desc.update(vllm_adapter.shim.kv_scale_metadata(self.model_runner.get_model(), self.model_runner.kv_caches))
        if len(kv_cache_config.kv_cache_groups) > 1:  # overlaid groups of pages (DeepSeek V4): veer/kvxlate/grouped.py
            desc.update(kv.kv_pages(self.vllm_config.compilation_config.static_forward_context, kv_cache_config,
                                    self.pools["kv_cache"].records,
                                    vllm_adapter.shim.kv_page_format(self.model_runner.get_model(), self.cache_config)))
        self.kv_desc = desc
        if self.kv_role == "fresh":
            self.keeper.call("put", key="kv_descriptor", value=desc)
        else:
            stored = kv.canonical_descriptor(self.keeper.call("get", key="kv_descriptor")["value"])
            if self.role == "attach-translate":
                old_records = self.keeper.call("get", key="pool/kv_cache")["value"]
                reasons = kv.translation_reasons(stored, desc, old_records, self.pools["kv_cache"].records)
                self.kv_compatible = not reasons
                self.keeper.call("put", key="kv_descriptor_new", value=desc)
                if reasons:
                    phase("kv_translation_refused", reasons=reasons)
            else:
                self.kv_compatible = desc == stored
            if not self.kv_compatible:  # say what differs: the router's fallback reason only says that it does
                diff = {k: (stored.get(k), desc[k]) for k in ("block_size", "num_blocks", "semantics") if stored.get(k) != desc[k]}
                pairs = list(zip(stored["layers"], desc["layers"]))
                diff["layers"] = (len(stored["layers"]), len(desc["layers"]), next(((i, a, b) for i, (a, b) in enumerate(pairs) if a != b), None))
                phase("kv_mismatch", stored_vs_mine=diff)
        phase("kv_init_done", num_blocks=kv_cache_config.num_blocks, layers=len(desc["layers"]))
        if KV_CKPT and self.kv_role == "fresh":  # the old release creates the DRAM copy, the new one maps the same files
            import time

            t0, self.ckpt_host = time.time(), []
            for i, (va, m) in enumerate(sorted(self.pools["kv_cache"].mappings.items())):
                host = torch.from_file(f"{KV_CKPT}-{self.rank}-{i}", shared=True, size=m.size, dtype=torch.uint8)
                rc = torch.cuda.cudart().cudaHostRegister(host.data_ptr(), m.size, 0)
                assert int(rc) == 0, f"cudaHostRegister of the KV checkpoint ({m.size} B) failed: {rc}"
                self.ckpt_host.append((va, m.size, host))
            phase("kv_ckpt_buffer", bytes=sum(s for _, s, _ in self.ckpt_host), seconds=round(time.time() - t0, 3))

    def compile_or_warm_up_model(self, *args, **kwargs):
        global GATE
        phase("warmup_start")
        out = super().compile_or_warm_up_model(*args, **kwargs)
        self.xlate_warmup_done = True
        GATE = None  # serving: no turns (vLLM also calls _dummy_run later)
        phase("warmup_done")
        return out

    # --- called through collective_rpc ---------------------------------------------------------------
    def veer_activate(self) -> None:
        """Attach role: remap the KV range from scratch to the live keeper chunks (same addresses)."""
        assert self.kv_compatible, "KV descriptor differs from the keeper's; refusing to activate"
        self.pools["kv_cache"].activate({layer["alloc"] for layer in self.kv_desc["layers"]})
        torch.cuda.synchronize()
        phase("kv_activated")

    def veer_sync(self) -> None:
        """Adoption point: after the scheduler stopped, wait until this rank's device work is done, so no
        old-engine kernel can still write KV the new engine is about to own (no late write)."""
        torch.cuda.synchronize()

    def _kv_copy(self, save: bool) -> float:
        """Whole KV pool between the GPU and its pinned DRAM copy (restart-and-KV-checkpointing baseline)."""
        import time

        from veer.client import tensor_at

        torch.cuda.synchronize()
        t0 = time.time()
        for va, size, host in self.ckpt_host:
            gpu = tensor_at(va, size)
            (host.copy_(gpu, non_blocking=True) if save else gpu.copy_(host, non_blocking=True))
        torch.cuda.synchronize()
        return time.time() - t0

    def veer_kv_save(self) -> float:
        """Frozen old release: copy the KV pool to DRAM (the last flush of a checkpoint kept while serving)."""
        return self._kv_copy(save=True)

    def veer_kv_load(self) -> float:
        """New release, after start-up: reload the KV pool from DRAM into the same blocks."""
        return self._kv_copy(save=False)

    def veer_kv_compatible(self) -> bool:
        """Attach role: does this engine's KV layout equal the stored one?"""
        return bool(self.kv_compatible)

    def veer_detach_kv(self) -> bool:
        """Frozen old engine: replace its KV imports with scratch during retirement."""
        self.pools["kv_cache"].deactivate({e["alloc"] for e in self.kv_desc["layers"]})
        torch.cuda.synchronize()
        phase("kv_detached")
        return True

    def veer_xlate_source(self, read_only: bool = False) -> bool:
        """Frozen source: publish current scales without tearing down its mappings."""
        torch.cuda.synchronize()
        if read_only:
            pool = self.pools["kv_cache"]
            for rec in pool.records:
                if rec[0] in {e["alloc"] for e in self.kv_desc["layers"]}:
                    pool.mappings[kv._va(rec)].set_access(True)
        self.kv_desc.update(vllm_adapter.shim.kv_scale_metadata(self.model_runner.get_model(), self.model_runner.kv_caches))
        self.keeper.call("put", key="kv_descriptor", value=self.kv_desc)
        return True

    def veer_drop_kv(self) -> bool:
        """Frozen source: release every import before waves need its memory."""
        self.veer_xlate_source()
        pool = self.pools["kv_cache"]
        indices = {e["alloc"] for e in self.kv_desc["layers"]}
        for rec in pool.records:
            if rec[0] in indices:
                pool.mappings[kv._va(rec)].unmap()
        torch.cuda.synchronize()
        return True

    def veer_restore_kv(self) -> bool:
        """Rollback is legal only while all source chunks are still held by the keeper."""
        pool = self.pools["kv_cache"]
        for e in {e["alloc"] for e in self.kv_desc["layers"]}:
            rec = next(r for r in pool.records if r[0] == e)
            va = kv._va(rec)
            info = self.keeper.call("info", id=pool.ids[va])
            assert set(info["live"]) == set(range(rec[1] // info["chunk"])), "source KV has missing chunks; replay required"
        for e in {e["alloc"] for e in self.kv_desc["layers"]}:
            rec = next(r for r in pool.records if r[0] == e)
            va = kv._va(rec)
            mapping = pool.mappings[va]
            if mapping.read_only:
                mapping.set_access(False)
            else:
                mapping.map_keeper(self.keeper, pool.ids[va], replace=True)
        torch.cuda.synchronize()
        return True

    def veer_xlate_open(self) -> dict:
        """Read-only source imports at fresh addresses; target graphs keep their scratch addresses."""
        assert self.role == "attach-translate" and self.kv_compatible
        try:
            version = self.keeper.call("version")
            assert version.get("translation_protocol") == 1 and {
                "publish_translation", "batch_extents_v1", "prepared_move_v1"
            } <= set(version.get("capabilities", []))
        except Exception as e:
            raise RuntimeError("KV translation requires both engines and the keeper to run this Veer version "
                               "(protocol 1 / publish_translation / batch_extents_v1 / prepared_move_v1); "
                               f"restart the legacy or incompatible keeper: {e}") from e
        stored = self.keeper.call("get", key="kv_descriptor")["value"]
        records = self.keeper.call("get", key="pool/kv_cache")["value"]
        self.xlate_src, self.xlate_old = kv.translation_layout(stored, records)
        self.kv_desc.update(vllm_adapter.shim.kv_scale_metadata(self.model_runner.get_model(), self.model_runner.kv_caches))
        self.xlate_dst, self.xlate_new = kv.translation_layout(self.kv_desc, self.pools["kv_cache"].records)
        assert {r[2] for r in self.xlate_old}.isdisjoint(r[2] for r in self.xlate_new), "target aliases source ownership"
        from veer.kvxlate import grouped
        self.xlate_pairs = (grouped.pairs(stored, records, self.kv_desc, self.pools["kv_cache"].records)
                            if grouped.is_grouped(self.kv_desc) else None)
        if self.xlate_pairs is None and self.model_runner.kv_caches:
            from veer.kvxlate import KVLayout
            actual = KVLayout.from_views(self.model_runner.kv_caches, self.kv_desc["logical_dims"],
                allocations=[(r[3], r[1]) for r in self.xlate_new], axis_order_verified=True,
                scales=self.kv_desc.get("scales"), fp8_format=self.kv_desc.get("fp8_format"))
            assert actual.to_dict() == self.xlate_dst.to_dict(), "target views disagree with keeper descriptor"
        self.xlate_maps = []
        self.xlate_ss, self.xlate_ds = [], []
        self.xlate_source_extents = []
        for rec in self.xlate_old:
            info = self.keeper.call("info", id=rec[2])
            assert len(info["live"]) * info["chunk"] == rec[1], "source KV has released chunks"
            m = Mapping.reserve(rec[1], torch.cuda.current_device(), read_only=True)
            self.xlate_maps.append(m)
            m.map_keeper(self.keeper, rec[2])
            self.xlate_ss.append(info["chunk"])
            self.xlate_source_extents.extend((len(self.xlate_ss)-1, first, count)
                                             for first, count in info.get("extents", []))
        for rec in self.xlate_new:
            self.xlate_ds.append(self.keeper.call("info", id=rec[2])["chunk"])
        self.xlate_sb = torch.tensor([m.va for m in self.xlate_maps], dtype=torch.int64, device="cuda")
        self.xlate_db = torch.tensor([r[3] for r in self.xlate_new], dtype=torch.int64, device="cuda")
        return {"ok": True, "source": self.xlate_src.to_dict(), "target": self.xlate_dst.to_dict(),
                "source_chunks": self.xlate_ss, "target_chunks": self.xlate_ds,
                "source_extents": self.xlate_source_extents,
                "group_map": None if self.xlate_pairs is None else grouped.group_map(stored, self.kv_desc),
                "free_bytes": torch.cuda.mem_get_info()[0]}

    def veer_remap_prepare(self, remap: list) -> dict:
        """Pre-freeze imports at serving VAs, always RO, with both forwards fenced."""
        assert self.role == "attach-translate" and getattr(self, "xlate_warmup_done", False), "remap before warm-up"
        assert not getattr(self, "xlate_forward_guard", False), "remap already prepared"
        self.xlate_forward_guard = True
        torch.cuda.synchronize()
        pool = self.pools["kv_cache"]
        pairs = [((self.xlate_old[a][2], c), (self.xlate_new[b][2], d)) for a,c,b,d in remap]
        sources = {(r[2], c) for a,r in enumerate(self.xlate_old) for c in range(r[1]//self.xlate_ss[a])}
        targets = {(r[2], c) for a,r in enumerate(self.xlate_new) for c in range(r[1]//self.xlate_ds[a])}
        assert len(pairs) == len(sources) == len(targets)
        assert {s for s,d in pairs} == sources and {d for s,d in pairs} == targets, "incomplete remap"
        begin = time.monotonic()
        prepared = self.keeper.call("prepare_move", pairs=pairs, progress_key="xlate_source_released")
        self.xlate_move_token = prepared["token"]
        info, fds = self.keeper.batch("export_batch", sorted(sources))
        imported = time.monotonic()
        routes = dict(pairs)
        import_s, map_s = imported-begin, 0.0
        try:
            assert len(info["runs"]) == len(fds)
            for r in self.xlate_new:
                pool.mappings[r[3]].read_only = True
            for run, fd in zip(info["runs"], fds):
                target = routes[run["id"], run["start"]]
                parts = pool.allocation(target[0]).map_run(run, fd, target=target)
                import_s += parts["import_s"]
                map_s += parts["map_s"]
        finally:
            for fd in fds:
                os.close(fd)
        self.veer_xlate_finish()
        self.xlate_remap_plan = [tuple(p) for p in remap]
        return {"ok": True, "import_s": import_s, "map_s": map_s, "read_only": True,
                "seconds": time.monotonic()-begin}

    def veer_xlate_enable(self) -> bool:
        """Called by injection/unpin, after every rank committed its remap."""
        if getattr(self, "xlate_forward_guard", False):
            assert getattr(self, "xlate_remap_committed", False), "enable before ownership commit"
            self.xlate_forward_guard = False
        return True

    def veer_xlate_check_source(self) -> bool:
        stored = self.keeper.call("get", key="kv_descriptor")["value"]
        current, _ = kv.translation_layout(stored, self.keeper.call("get", key="pool/kv_cache")["value"])
        assert current.to_dict() == self.xlate_src.to_dict(), "source layout/scales changed after preparation"
        return True

    def veer_xlate_prepare(self, waves: list, verify: bool = False) -> dict:
        """Prepare one ordered index table and all full-wave slices before the freeze."""
        from veer.kvxlate.kernel import prepare_translation, warmup, zero_byte_ranges
        from veer.kvxlate.zero import write_pattern
        self.xlate_prepared = self.xlate_verify = None
        self.xlate_waves, self.xlate_offsets = [], []
        ids = [b for wave in waves for b in wave]
        if getattr(self, "xlate_pairs", None) is not None:  # grouped pages: one table per (group, page size) over every block, block id = row
            assert not verify, "the in-run byte check is not implemented for grouped KV pages; run without verify_kv"
            every = list(range(self.xlate_src.num_blocks))
            self.xlate_grouped = [(p, prepare_translation(p.src, self.xlate_sb, p.dst, self.xlate_db, every, every))
                                  for p in self.xlate_pairs]
            for _, prepared in self.xlate_grouped:
                warmup(prepared)
            self.xlate_offsets = [{b: b for b in w} for w in waves]
            self.xlate_write_pattern = write_pattern(self.xlate_dst)
            zero_byte_ranges([(0, 1)], self.xlate_db.device, warmup=True)
            torch.cuda.synchronize()
            return {"ok": True, "free_bytes": torch.cuda.mem_get_info()[0]}
        self.xlate_prepared = prepare_translation(self.xlate_src, self.xlate_sb, self.xlate_dst,
                                                  self.xlate_db, ids, ids)
        self.xlate_waves, self.xlate_offsets = [], []
        offset = 0
        for ids in waves:
            self.xlate_offsets.append({b: offset+i for i,b in enumerate(ids)})
            self.xlate_waves.append(self.xlate_prepared.prepare_wave(offset, offset+len(ids)))
            offset += len(ids)
        warmup(self.xlate_prepared)
        self.xlate_write_pattern = write_pattern(self.xlate_dst)
        zero_byte_ranges([(0, 1)], self.xlate_db.device, warmup=True)
        self.xlate_verify = None
        if verify:
            from veer.vllm_adapter.verify import Verifier
            self.xlate_verify = Verifier(self.xlate_prepared)
            self.xlate_verify.warmup()
        torch.cuda.synchronize()
        return {"ok": True, "free_bytes": torch.cuda.mem_get_info()[0]}

    def veer_xlate_memory(self) -> dict:
        return {"ok": True, "free_bytes": torch.cuda.mem_get_info()[0]}

    def veer_xlate_preback(self, chunks: list) -> dict:
        """Before freeze: create/map/zero private target backing; never read source."""
        try:
            result = self.veer_xlate_copy(-1, [], chunks)
        except Exception as e:
            if isinstance(e, torch.OutOfMemoryError) or "CUDA_ERROR_OUT_OF_MEMORY" in str(e):
                return {"ok": False, "preback_oom": str(e)}
            raise
        self.pools["kv_cache"].assert_backed()
        return result

    def veer_xlate_unback(self) -> dict:
        """Undo a drained preback OOM without closing source imports or prepared tables."""
        torch.cuda.synchronize()
        pool = self.pools["kv_cache"]
        for rec in self.xlate_new:
            info = self.keeper.call("info", id=rec[2])
            mapping = pool.mappings[rec[3]]
            offsets = [i * info["chunk"] for i in info["live"]]
            mapping.unmap(offsets)
            mapping.map_scratch(info["chunk"], offsets)
            self.keeper.call("release_chunks", id=rec[2], indices=info["live"])
        torch.cuda.synchronize()
        return self.veer_xlate_memory()

    def veer_xlate_copy(self, index: int, block_ids: list, create_chunks: list, owners: list | None = None) -> dict:
        """Copy/verify only. Grouped pages: `owners` gives each block's old KV cache group as [block, group] pairs."""
        pool = self.pools["kv_cache"]
        parts = dict(import_s=0.0, map_s=0.0, zero_s=0.0, kernel_s=0.0, release_s=0.0, map_calls=0)
        grouped = getattr(self, "xlate_pairs", None) is not None
        if create_chunks:
            parts.update(pool.restore_batch([(self.xlate_new[a][2], c) for a,c in create_chunks]))
            from veer.kvxlate.zero import unwritten
            from veer.kvxlate.kernel import zero_byte_ranges
            t = time.monotonic()
            # grouped: a block's owner pages do not fill it (padding, other groups' overlay), so zero whole new chunks
            ranges = [(self.xlate_new[a][3]+lo, hi-lo) for a,lo,hi in
                      unwritten(self.xlate_write_pattern, self.xlate_ds, create_chunks, [] if grouped else block_ids)]
            zero_byte_ranges(ranges, self.xlate_db.device)
            torch.cuda.synchronize()
            parts["zero_s"] = time.monotonic()-t
            parts["zero_bytes"] = sum(n for _,n in ranges)
        t = time.monotonic()
        if block_ids and grouped:
            from dataclasses import replace
            assert all(b in self.xlate_offsets[index] for b in block_ids), "selection outside prepared wave"
            owner = dict(map(tuple, owners or []))
            assert set(block_ids) <= owner.keys(), "grouped KV copy without the owner group of every block"
            moved = 0
            for p, prepared in self.xlate_grouped:
                mine = [b for b in block_ids if owner[b] == p.old_group]
                if not mine:
                    continue
                full = prepared._full._args
                rows = torch.tensor(mine, dtype=torch.int64, device=full[4].device)
                wave = replace(prepared.prepare_wave(0, len(mine)), _args=(*full[:4], full[4].index_select(0, rows),
                               full[5].index_select(0, rows), *full[6:9], len(mine)))
                wave.run()
                moved += len(mine) * p.src.num_layers * 2 * p.src.head_size
            torch.cuda.synchronize()
            parts["kernel_s"] = time.monotonic()-t
            return {"ok": True, **parts, "blocks": len(block_ids), "free_bytes": torch.cuda.mem_get_info()[0],
                    "bytes": moved}
        if block_ids:
            offsets = self.xlate_offsets[index]
            assert all(b in offsets for b in block_ids), "selection outside prepared wave"
            if len(block_ids) == len(offsets):
                wave = self.xlate_waves[index]
            else:
                from dataclasses import replace
                full = self.xlate_prepared._full._args
                positions = torch.tensor([offsets[b] for b in block_ids], dtype=torch.int64, device=full[4].device)
                wave = self.xlate_prepared.prepare_wave(0, len(block_ids))
                wave = replace(wave, _args=(*full[:4], full[4].index_select(0, positions),
                    full[5].index_select(0, positions), *full[6:9], len(block_ids)))
            wave.run()
            if self.xlate_verify is not None:
                self.xlate_verify.run(wave)
        torch.cuda.synchronize()
        parts["kernel_s"] = time.monotonic()-t
        dst = self.xlate_dst
        size = len(block_ids) * dst.block_size * dst.num_layers
        return {"ok": True, **parts, "blocks": len(block_ids), "free_bytes": torch.cuda.mem_get_info()[0],
                "bytes": size * dst.num_kv_heads * sum(dst.widths) * dst.itemsize}

    def veer_xlate_release(self, free_chunks: list, remap: bool | list | None = None) -> dict:
        """Only this RPC changes source ownership or release markers."""
        torch.cuda.synchronize()
        begin = time.monotonic()
        if remap is not None:
            assert self.xlate_forward_guard and (remap is True or [tuple(p) for p in remap] == self.xlate_remap_plan), "unprepared remap"
            pool = self.pools["kv_cache"]
            for rec in self.xlate_new:
                pool.mappings[rec[3]].set_access(False)
            access = time.monotonic()
            self.keeper.call("commit_move", token=self.xlate_move_token)
            self.xlate_remap_committed = True
            return {"ok": True, "access_s": access-begin, "commit_s": time.monotonic()-access,
                    "release_s": time.monotonic()-begin}
        else:
            for a,chunks in _chunks(free_chunks).items():
                self.xlate_maps[a].unmap([c*self.xlate_ss[a] for c in chunks])
            if free_chunks:
                self.keeper.call("release_batch", chunks=[(self.xlate_old[a][2],c) for a,c in free_chunks],
                                 progress_key="xlate_source_released")
        torch.cuda.synchronize()
        return {"ok": True, "release_s": time.monotonic()-begin, "free_bytes": torch.cuda.mem_get_info()[0]}

    def veer_xlate_finish(self) -> bool:
        """Drop read-only source imports after copy; never touch serving target KV."""
        for m in getattr(self, "xlate_maps", []):
            m.close()
        self.xlate_maps = []
        return True

    def veer_xlate_close(self, replay: bool = False) -> bool:
        """Back every free target block too: after release the scheduler may allocate any of them."""
        torch.cuda.synchronize()
        self.veer_xlate_finish()
        pool = self.pools["kv_cache"]
        for r in pool.records:
            info = self.keeper.call("info", id=r[2])
            mapping = pool.mappings[r[3]]
            missing = [i for i in range(r[1] // info["chunk"])
                       if replay or mapping.keeper_chunks.get(i * info["chunk"]) != (r[2], i)]
            if missing:
                pool.restore_chunks(missing, id=r[2], zero=True)
        pool.assert_backed()
        torch.cuda.synchronize()
        return True

    def veer_xlate_publish(self) -> bool:
        """Publish only after every rank finished, preserving old metadata throughout rollback."""
        self.pools["kv_cache"].assert_backed()
        self.keeper.call("publish_translation", records=self.pools["kv_cache"].records, descriptor=self.kv_desc)
        return True

    def veer_kv_checksum(self, block_ids: list[int]) -> list[int]:
        """Hash logical K/V order, so layout-only translations compare across releases."""
        from veer.kvxlate import grouped
        from veer.kvxlate.reference import logical_components
        assert not grouped.is_grouped(self.kv_desc), \
            "KV checksums of grouped pages are not implemented (a block holds only its owner group's pages); run without verify_kv"
        layout, records = kv.translation_layout(self.kv_desc, self.pools["kv_cache"].records)
        bases = [tensor_at(kv._va(r), r[1]) for r in records]
        out = []
        for b in block_ids:
            words = torch.cat([c.contiguous().view(torch.uint8).flatten()
                               for c in logical_components(layout, bases, [b])]).long()
            weights = torch.arange(1, words.numel() + 1, device=words.device, dtype=torch.int64)
            out.append(int((words * weights).sum().item()))
        return out


def _chunks(pairs: list) -> dict:
    out = {}
    for allocation, chunk in pairs:
        out.setdefault(allocation, []).append(chunk)
    return out
