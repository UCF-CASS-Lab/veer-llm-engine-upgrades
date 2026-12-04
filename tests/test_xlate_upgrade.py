"""GPU-free: the KV translation upgrade with fake engines, a local keeper and CPU stand-ins for CUDA memory."""

import ast
import asyncio
import importlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace, SimpleNamespace as S

import aiohttp
import pytest
import torch
from torch import nn

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

interpreted = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason='kernels run on CPU tensors: CUDA_VISIBLE_DEVICES= python -m pytest tests -m "not gpu"',
)

from veer import client, upgrade, vmm
from veer.client import KeeperPool, Mapping
from veer.keeper import Keeper, MAX_FDS
from veer.kvxlate import plan_waves
from veer.kvxlate.kernel import translate
from veer.kvxlate.reference import logical
from veer.kvxlate.zero import unwritten, write_pattern
from veer.router import Engine as HTTPEngine, Router, StreamControlError
from veer.vllm_adapter import kv
from veer.xlate_plan import chunk_remap


@pytest.fixture
def keeper(monkeypatch):
    handles, freed = [], []
    monkeypatch.setattr(vmm, "init", lambda: None)
    monkeypatch.setattr(vmm, "granularity", lambda _: 64)

    def create(size, device):
        handles.append((size, device))
        return len(handles)

    monkeypatch.setattr(vmm, "create", create)
    monkeypatch.setattr(vmm, "release", freed.append)
    k = Keeper()
    k.created, k.freed = handles, freed
    return k


def test_unbacked_alloc_lazy_recreate_and_release_marker(keeper):
    a = keeper.alloc("kv", 257, 128, backed=False)
    assert a["size"] == 384 and not keeper.created
    assert keeper.info(a["id"])["live"] == []
    assert keeper.stats()["bytes"] == {"kv": 0}
    with pytest.raises(ValueError, match="released"):
        keeper.export(a["id"], [0])
    keeper.recreate_chunks(a["id"], [2, 0])
    keeper.recreate_chunks(a["id"], [2])
    assert len(keeper.created) == 2 and keeper.stats()["bytes"]["kv"] == 256
    keeper.put("released", False)
    keeper.release_chunks(a["id"], [1], progress_key="released")
    assert not keeper.get("released")["value"]
    keeper.release_chunks(a["id"], [0], progress_key="released")
    assert keeper.get("released")["value"] and len(keeper.freed) == 1
    keeper.free(a["id"])
    assert len(keeper.freed) == 2


def test_arbitrary_allocation_chunks():
    events = []

    class Map:
        def unmap(self, xs):
            events.append(("unmap", xs))

        def map_scratch(self, chunk, xs):
            events.append(("scratch", chunk, xs))

        def map_keeper(self, k, id, xs, replace):
            events.append(("map", id, xs, replace))

    pool = object.__new__(KeeperPool)
    pool.chunk, pool.ids, pool.mappings = 128, {11: 7, 22: 8}, {11: Map(), 22: Map()}
    pool.keeper = SimpleNamespace(call=lambda op, **kw: events.append((op, kw)))
    pool.release_chunks([1], id=8)
    pool.restore_chunks([1], id=8)
    assert events == [
        ("unmap", [128]),
        ("scratch", 128, [128]),
        ("release_chunks", {"id": 8, "indices": [1]}),
        ("recreate_chunks", {"id": 8, "indices": [1]}),
        ("map", 8, [1], True),
    ]


def pool(family, n=4, dtype=torch.bfloat16, b=8):
    l, h, d = 2, 2, 4
    if family == "P":
        bases = [torch.empty(b, 2, n, h, d, dtype=dtype) for _ in range(l)]
        views, label = bases, "B K N H D"
    elif family == "C":
        bases = [torch.empty(b, n, h, 2 * d, dtype=dtype) for _ in range(l)]
        views, label = [t.permute(0, 2, 1, 3) for t in bases], "B H N C"
    elif family == "LBNHC":
        bases = [torch.empty(l, b, n, h, 2 * d, dtype=dtype)]
        views, label = [t.permute(0, 2, 1, 3) for t in bases[0]], "B H N C"
    else:
        bases = [torch.empty(b, l, n, h, 2 * d, dtype=dtype)]
        views, label = [bases[0][:, i].permute(0, 2, 1, 3) for i in range(l)], "B H N C"
    records = [(i, t.untyped_storage().nbytes(), 100 + i, t.data_ptr()) for i, t in enumerate(bases)]
    desc = kv.kv_descriptor(
        views, records, n, b, {"backends": ["FLASH_ATTN"], "kv_dtypes": ["auto"], "layout": family}, label
    )
    if dtype == torch.float8_e4m3fn:
        desc["scales"] = [[0.5, 2.0]] * l
    layout, records = kv.translation_layout(desc, records)
    return layout, bases, desc, records


def test_block_size_change_is_refused():
    _, _, sd, sr = pool("P", n=4)
    _, _, dd, dr = pool("C", n=8)
    assert kv.translation_reasons(sd, dd, sr, dr) == ["KV block_size differs"]


def opened(src, dst, free=256 * 1024**2 + 4096):
    return {
        "source": src.to_dict(),
        "target": dst.to_dict(),
        "source_chunks": [128] * len(src.allocation_bytes),
        "target_chunks": [128] * len(dst.allocation_bytes),
        "free_bytes": free,
    }


@interpreted
@pytest.mark.parametrize("old,new", [("P", "C"), ("C", "LBNHC"), ("C", "BLNHC")])
def test_descriptor_and_wave_kernel_wiring(old, new):
    src, sb, sd, sr = pool(old)
    dst, db, dd, dr = pool(new)
    assert not kv.translation_reasons(sd, dd, sr, dr)
    for t in sb:
        t.view(torch.int16).random_(-32000, 32000)
    for t in db:
        t.view(torch.uint8).fill_(77)
    ids = [1, 2, 5]
    plan, budget = upgrade._wave_plan([opened(src, dst), opened(src, dst, 256 * 1024**2 + 2048)], ids)
    assert budget == 2048 and plan.peak_extra_bytes <= budget
    created, released, copied = set(), set(), []
    for wave in plan.waves:
        assert not created.intersection(wave.target_chunks)
        assert not released.intersection(wave.source_chunks)
        created.update(wave.target_chunks)
        translate(
            src,
            torch.tensor([t.data_ptr() for t in sb]),
            dst,
            torch.tensor([t.data_ptr() for t in db]),
            wave.block_ids,
            wave.block_ids,
        )
        released.update(wave.source_chunks)
        copied.extend(wave.block_ids)
    assert sorted(copied) == ids
    assert torch.equal(logical(src, sb, ids).view(torch.int16), logical(dst, db, ids).view(torch.int16))
    assert (logical(dst, db, [0, 3, 4, 6, 7]).view(torch.uint8) == 77).all()
    a, offset = dst.alloc[0][0], dst.base[0][0] // 2 + ids[0] * dst.strides[0][0][0]
    db[a].view(torch.int16).flatten()[offset] ^= 1
    assert not torch.equal(logical(src, sb, ids).view(torch.int16), logical(dst, db, ids).view(torch.int16))


def test_wave_budget_refuses_before_translation():
    src, *_ = pool("C")
    dst, *_ = pool("BLNHC")
    with pytest.raises(ValueError, match="budget"):
        upgrade._wave_plan([opened(src, dst, 256 * 1024**2 + 1)], list(range(src.num_blocks)))


def test_dtype_or_scale_change_needs_target_scales():
    _, _, sd, sr = pool("P")
    _, _, dd, dr = pool("C", dtype=torch.float8_e4m3fn)
    assert kv.translation_reasons(sd, dd, sr, dr) == []
    assert kv.translation_reasons(dd, sd, dr, sr) == ["KV dtype float8_e4m3fn source with scales other than 1.0"]
    assert kv.translation_reasons({**dd, "scales": [[1.0, 1.0]] * 2}, sd, dr, sr) == []
    _, _, sd, sr = pool("P", dtype=torch.float8_e4m3fn)
    assert kv.translation_reasons(sd, {**dd, "scales": [[0.5, 1.0]] * 2}, sr, dr) == []
    assert kv.translation_reasons(sd, {**dd, "scales": None}, sr, dr) == ["KV dtype float8_e4m3fn target without scales"]


@pytest.mark.parametrize(
    "version,label",
    [
        ("0.22.1", "K B N H D"),
        ("0.25.1", "B K N H D"),
        ("0.26.0", "B H N C"),
        ("0.28.0", "B H N C"),
        ("0.29.0", "B H N C"),
    ],
)
def test_release_axis_labels(version, label):
    assert kv.kv_dims(version) == label


@pytest.mark.parametrize(
    "verdict,level",
    [
        ({}, "full"),
        ({"kv_translate": ["placement"]}, "translate"),
        ({"kv": ["count"], "kv_translate": ["dtype"]}, "weights"),
        ({"weights": ["shape"], "kv_translate": ["axes"]}, "none"),
    ],
)
def test_verdict_selection(verdict, level):
    r = SimpleNamespace(compat={"weights": [], "kv": [], **verdict})
    assert upgrade._reuse(r)[0] == level


def attention(monkeypatch):
    name = "vllm.model_executor.layers.attention.attention"
    module = sys.modules.get(name)
    if module is None or not hasattr(module, "Attention"):
        module = ModuleType(name)
        module.Attention = type("Attention", (nn.Module,), {"__module__": name})
        monkeypatch.setitem(sys.modules, name, module)
    m = object.__new__(module.Attention)
    nn.Module.__init__(m)
    kv.scale_context(m, "0.25.1", "0.26.0")
    m.attn_backend, m.kv_cache_dtype = object(), "auto"
    m.register_buffer("_k_scale", torch.tensor(2.0))
    m.register_buffer("_v_scale", torch.tensor(3.0))
    with torch.device("meta"):
        m._k_scale_cpu, m._v_scale_cpu = torch.tensor(1.0), torch.tensor(1.0)
        m.register_buffer("_q_scale", torch.tensor(1.0))
        m.register_buffer("_prob_scale", torch.tensor(1.0))
        m.k_range = torch.tensor(3.0)
    return m


def test_attention_adapter_defaults_and_cpu_mirrors(monkeypatch):
    m = attention(monkeypatch)
    assert kv.weight_mismatches(m, {}) == []
    defaults = {"_q_scale": torch.tensor(1.0), "_prob_scale": torch.tensor(1.0), "k_range": torch.tensor(3.0)}
    added = kv.materialize_scales(m, {}, "cpu", defaults)
    assert set(added) == {"_k_scale_cpu", "_v_scale_cpu", "_q_scale", "_prob_scale", "k_range"}
    assert m._k_scale_cpu.item() == 2.0 and m._v_scale_cpu.item() == 3.0
    assert m._q_scale.item() == 1.0 and m.k_range.item() == 3.0
    table = {"q_range": {"shape": [], "dtype": "float32", "kind": "attr"}, "k_range": {}, "unexpected": {}}
    assert kv.adapt_weight_table(m, table) == {"k_range": {}, "unexpected": {}}
    m.extra = torch.empty(1, device="meta")
    assert kv.weight_mismatches(m, {}) == ["extra: not in the weight table"]
    m._q_scale = torch.empty(2)
    assert not kv.scale_adapter(m, "_q_scale")


@pytest.fixture
def worker_module(monkeypatch):
    mod = ModuleType("vllm.v1.worker.gpu_worker")
    mod.Worker = object
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    sys.modules.pop("veer.vllm_adapter.worker", None)
    module = importlib.import_module("veer.vllm_adapter.worker")
    monkeypatch.setattr(module.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(module.torch.cuda, "mem_get_info", lambda: (4 << 30, 8 << 30))
    yield module
    sys.modules.pop("veer.vllm_adapter.worker", None)


@interpreted
def test_worker_wave_frees_only_after_sync(worker_module, monkeypatch):
    mod, events = worker_module, []
    w = mod.VeerWorker()
    src, sb, *_ = pool("P")
    dst, db, *_ = pool("C")
    for t in sb:
        t.uniform_(-1, 1)
    w.xlate_src, w.xlate_dst = src, dst
    w.xlate_sb = torch.tensor([t.data_ptr() for t in sb])
    w.xlate_db = torch.tensor([t.data_ptr() for t in db])
    w.xlate_new = [(i, t.numel() * t.element_size(), 9 + i, t.data_ptr()) for i, t in enumerate(db)]
    w.xlate_ds = [128] * len(db)
    w.xlate_old, w.xlate_ss = [(0, 1024, 7, 0)], [128]
    w.xlate_maps = [SimpleNamespace(unmap=lambda xs: events.append(("unmap", xs)))]
    w.pools = {"kv_cache": SimpleNamespace(restore_chunks=lambda xs, id: events.append(("create", id, xs)))}
    w.keeper = SimpleNamespace(call=lambda op, **kw: events.append((op, kw)))
    monkeypatch.setattr(mod.torch.cuda, "synchronize", lambda: events.append(("sync",)))
    w.xlate_dst = dst
    w.veer_xlate_prepare([[1]])
    events.clear()
    w.pools["kv_cache"].restore_batch = lambda xs: events.append(("create", xs)) or {}
    out = w.veer_xlate_copy(0, [1], [[0, 1]])
    assert out["ok"] and out["blocks"] == 1
    assert [x[0] for x in events] == ["create", "sync", "sync"]
    assert w.veer_xlate_release([[0, 1]])
    assert [x[0] for x in events] == ["create", "sync", "sync", "sync", "unmap", "release_batch", "sync"]
    assert events[-2][1]["progress_key"] == "xlate_source_released"


class Engine:
    def __init__(self, name, events):
        self.name, self.events, self.dead = name, events, False
        self.proc = SimpleNamespace(poll=lambda: 0 if self.dead else None)

    async def call(self, kind, method, *args):
        self.events.append((self.name, method))
        return [True] if kind == "rpc" else True

    async def kill(self):
        self.dead = True
        self.events.append((self.name, "kill"))


@pytest.mark.parametrize("released", [False, True])
def test_pause_rollback_or_replay_after_partial_rank_failure(tmp_path, monkeypatch, released):
    async def run():
        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "fake", "engine_args": {}})
        r.translating = True
        old, new = Engine("old", events), Engine("new", events)
        r.engine = old

        async def freeze(_):
            r.hold()
            return []

        async def adopt(*args):
            r.xlate_dropped = True
            raise RuntimeError("rank failed after partial wave")

        monkeypatch.setattr(upgrade, "_freeze", freeze)
        monkeypatch.setattr(upgrade, "_adopt", adopt)
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        monkeypatch.setattr(upgrade, "_keeper", lambda *a, **kw: [{"value": released}])
        monkeypatch.setattr(upgrade, "_discard_translation", lambda _: events.append(("keeper", "discard")))
        replacement = Engine("replacement", events)

        async def start(*a):
            return replacement

        monkeypatch.setattr(upgrade, "_start_new", start)
        result = await upgrade._pause(r, old, new, True)
        assert result is released and r.resumed.is_set()
        if released:
            assert r.engine is replacement and old.dead and new.dead
            assert ("old", "veer_restore_kv") not in events
        else:
            assert r.engine is old and new.dead
            assert events.index(("old", "veer_restore_kv")) < events.index(("old", "veer_unfreeze"))
        phases = [json.loads(s) for s in (tmp_path / "router_phases.jsonl").read_text().splitlines()]
        assert any(
            p["phase"] == ("fallback" if released else "rollback") and "rank failed" in p["reason"] for p in phases
        )

    asyncio.run(run())


def test_collective_result_count_checked():
    r = SimpleNamespace(config={"gpus": ["a", "b"]})
    with pytest.raises(AssertionError, match="missing rank"):
        asyncio.run(upgrade._rpc(r, Engine("new", []), "veer_drop_kv"))


def test_translate_pool_keeps_auxiliary_buffers_backed(keeper, monkeypatch):
    import veer.client as client

    events = []

    class Map:
        def __init__(self, size):
            self.size, self.va = size, 10000 + len(events) * 1024

        def map_keeper(self, k, id):
            events.append(("live", id))

        def map_scratch(self, chunk):
            events.append(("scratch", chunk))

    monkeypatch.setattr(client.vmm, "use_primary_context", lambda _: None)
    monkeypatch.setattr(client.Mapping, "reserve", lambda size, device, chunk: Map(size))
    pool = object.__new__(KeeperPool)
    pool.keeper = SimpleNamespace(call=lambda op, **kw: getattr(keeper, op)(**kw))
    pool.role, pool.tag, pool.chunk, pool.scratch_sizes = "attach-translate", "kv_cache", 128, {1024}
    pool.records, pool.ids, pool.mappings = [], {}, {}
    try:
        pool.malloc(1024, 0)
        pool.malloc(256, 0)
        assert events == [("scratch", 128), ("live", 2)]
        assert keeper.info(1)["live"] == [] and keeper.info(2)["live"] == [0, 1]
        assert keeper.get("pool/kv_cache_new")["value"] == pool.records
        assert "pool/kv_cache" not in keeper.meta
    finally:
        for va in pool.mappings:
            client._pools.pop(va, None)


def test_open_uses_read_only_source_and_own_target(worker_module, monkeypatch):
    mod, events = worker_module, []
    _, _, sd, sr = pool("P")
    _, _, dd, dr = pool("BLNHC")
    dr = [(i, size, id + 50, va) for i, size, id, va in dr]
    metadata = {"kv_descriptor": sd, "pool/kv_cache": sr}

    def call(op, **kw):
        if op == "version":
            return {
                "translation_protocol": 1,
                "capabilities": ["publish_translation", "batch_extents_v1", "prepared_move_v1"],
            }
        if op == "get":
            return {"value": metadata[kw["key"]]}
        r = next(r for r in sr + dr if r[2] == kw["id"])
        return {"chunk": 128, "live": list(range(r[1] // 128)), "size": r[1]}

    def reserve(size, device, read_only):
        assert read_only
        m = SimpleNamespace(
            va=900000 + len(events) * 100000, size=size, map_keeper=lambda k, id: events.append(("import", id))
        )
        return m

    monkeypatch.setattr(mod.Mapping, "reserve", reserve)
    monkeypatch.setattr(mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mod.torch.cuda, "mem_get_info", lambda: (333, 999))
    real_tensor = torch.tensor
    monkeypatch.setattr(mod.torch, "tensor", lambda *a, **kw: real_tensor(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(mod.vllm_adapter, "shim", SimpleNamespace(kv_scale_metadata=lambda *a: {}))
    w = mod.VeerWorker()
    w.role, w.kv_compatible, w.kv_desc = "attach-translate", True, dd
    w.keeper = SimpleNamespace(call=call)
    w.model_runner = SimpleNamespace(get_model=lambda: None, kv_caches=[])
    w.pools = {"kv_cache": SimpleNamespace(records=dr)}
    result = w.veer_xlate_open()
    assert events == [("import", r[2]) for r in sr]
    assert result["free_bytes"] == 333 and len(result["source_chunks"]) == 2
    assert w.xlate_db.tolist() == [r[3] for r in dr]
    assert set(w.xlate_sb.tolist()).isdisjoint(r[3] for r in sr)


@interpreted
def test_translation_failure_keeps_source_imports(worker_module, monkeypatch):
    events = []
    w = worker_module.VeerWorker()
    w.pools = {"kv_cache": SimpleNamespace(restore_batch=lambda *a, **kw: events.append("create") or {})}
    target = torch.empty(128, dtype=torch.uint8)
    w.xlate_new = [(0, 128, 9, target.data_ptr())]
    w.xlate_src = w.xlate_dst = w.xlate_sb = w.xlate_db = None
    w.xlate_ds, w.xlate_write_pattern, w.xlate_db = [128], [], torch.tensor([target.data_ptr()])
    w.xlate_maps = [SimpleNamespace(unmap=lambda _: events.append("unmap"))]
    w.keeper = SimpleNamespace(call=lambda *a, **kw: events.append("release"))

    def fail(*args):
        raise RuntimeError("kernel failed")

    w.xlate_offsets = [{1: 0}]
    w.xlate_waves = [SimpleNamespace(run=fail)]
    w.xlate_verify = None
    with pytest.raises(RuntimeError, match="kernel failed"):
        w.veer_xlate_copy(0, [1], [[0, 0]])
    assert events == ["create"]


def test_close_backs_unused_target_chunks(worker_module):
    events = []
    w = worker_module.VeerWorker()
    w.xlate_maps = [SimpleNamespace(close=lambda: events.append("close source"))]
    w.keeper = SimpleNamespace(call=lambda op, **kw: {"size": 384, "chunk": 128, "live": [1]})
    w.pools = {
        "kv_cache": SimpleNamespace(
            records=[(0, 384, 7, 99)],
            restore_chunks=lambda xs, id, **kw: events.append((id, xs)),
            mappings={99: SimpleNamespace(keeper_chunks={128: (7, 1)})},
            assert_backed=lambda: None,
        )
    }
    assert w.veer_xlate_close()
    assert events == ["close source", (7, [0, 2])]


def test_prepared_engine_failure_restarts_with_weights(tmp_path, monkeypatch):
    async def run():
        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        r.translating, r.xlate_sources = True, [[(0, 128, 7, 1)]]
        new, replacement = Engine("broken", events), Engine("replacement", events)

        async def failed(*a):
            raise RuntimeError("CUDA context lost")

        new.call = failed

        async def start(router, role):
            assert role == "attach-weights"
            return replacement

        monkeypatch.setattr(upgrade, "_start_new", start)
        monkeypatch.setattr(upgrade, "_discard_translation", lambda _: events.append("discard target"))
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: events.append(("free", kw["id"])))
        assert await upgrade._replay_translation(r, new) is replacement
        assert new.dead and not r.translating and ("free", 7) in events

    asyncio.run(run())


def test_full_pool_growth_must_fit_even_with_no_live_requests():
    src, *_ = pool("C")
    dst, *_ = pool("BLNHC", b=16)
    with pytest.raises(ValueError, match="full target pool"):
        upgrade._wave_plan([opened(src, dst, 256 * 1024**2 + 128)], [])


def test_unknown_collective_reply_is_failure():
    async def reply(*args):
        return [{"error": "rank failed"}]

    with pytest.raises(AssertionError, match="rank failed"):
        asyncio.run(upgrade._rpc(SimpleNamespace(config={"gpu": "a"}), SimpleNamespace(call=reply), "wave"))


@pytest.fixture
def shim_module(monkeypatch):
    def module(name, **attrs):
        mod = ModuleType(name)
        vars(mod).update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    module("vllm.utils.hashing", get_hash_fn_by_name=lambda _: None)
    module("vllm.v1.core.kv_cache_utils", hash_block_tokens=lambda *a: None)
    module("vllm.v1.core.sched.interface", PauseState=SimpleNamespace())
    module("vllm.v1.core.sched.scheduler", Scheduler=type("Scheduler", (), {"add_request": lambda *a: None}))
    module("vllm.v1.engine.core", EngineCore=type("EngineCore", (), {}))

    class Fp8LinearMethod:
        pass

    class Fp8MoEMethod:
        pass

    class BaseKVCacheMethod:
        pass

    class UnquantizedLinearMethod:
        pass

    calls = []

    def make_fp8_moe_kernel(*, moe_quant_config, moe_config, fp8_backend, experts_cls, routing_tables, layer=None):
        calls.append((moe_quant_config, routing_tables, layer))
        return "rebuilt"

    module(
        "vllm.model_executor.layers.quantization.fp8",
        Fp8LinearMethod=Fp8LinearMethod,
        Fp8MoEMethod=Fp8MoEMethod,
        make_fp8_moe_kernel=make_fp8_moe_kernel,
    )
    module("vllm.model_executor.layers.quantization.kv_cache", BaseKVCacheMethod=BaseKVCacheMethod)
    module("vllm.model_executor.layers.linear", UnquantizedLinearMethod=UnquantizedLinearMethod)
    module(
        "vllm.model_executor.layers.vocab_parallel_embedding",
        UnquantizedEmbeddingMethod=type("UnquantizedEmbeddingMethod", (), {}),
    )
    name = "veer.vllm_adapter.shims.v0_30"
    sys.modules.pop(name, None)
    shim = importlib.import_module(name)
    yield shim, Fp8LinearMethod, Fp8MoEMethod, BaseKVCacheMethod, calls
    sys.modules.pop(name, None)


def test_older_fp8_rebuild_never_reprocesses_weights(shim_module, monkeypatch):
    shim, Linear, Moe, KV, calls = shim_module
    model = nn.Module()
    model.linear, model.experts, model.attn = nn.Module(), nn.Module(), attention(monkeypatch)
    kv.scale_context(model, "0.25.1", "0.26.0")
    linear, moe = Linear(), Moe()
    linear.block_quant = moe.block_quant = True
    linear.fp8_linear = type("TritonFp8BlockScaledMMKernel", (), {})()
    moe.fp8_backend = SimpleNamespace(name="TRITON")
    moe.moe, moe.experts_cls = object(), object()
    moe.get_fused_moe_quant_config = lambda _: "quant config"
    model.experts._expert_routing_tables = lambda: "routing"
    model.linear.quant_method, model.experts.quant_method, model.attn.quant_method = linear, moe, KV()
    model.attn.impl = SimpleNamespace(process_weights_after_loading=lambda _: None)
    original = model.attn._k_scale
    for leaf in ("q_scale", "k_scale", "v_scale", "prob_scale"):
        model.attn.register_parameter(leaf, nn.Parameter(torch.empty((), device="meta")))
    kv.materialize_scales(
        model,
        {},
        "cpu",
        {"_q_scale": torch.tensor(1.0), "_prob_scale": torch.tensor(1.0), "k_range": torch.tensor(3.0)},
    )
    shim.rebuild_older_state(model, SimpleNamespace(dtype=torch.bfloat16))
    assert model.experts.quant_method.moe_kernel == "rebuilt" and len(calls) == 1
    assert model.linear.input_scale is None and original.item() == 2.0
    assert model.attn._k_scale.item() == model.attn._k_scale_cpu.item() == 1.0
    assert not hasattr(model.attn, "k_scale") and not model.attn.calculate_kv_scales
    linear.fp8_linear = object()
    with pytest.raises(AssertionError, match="verified Triton"):
        shim.rebuild_older_state(model, SimpleNamespace(dtype=torch.bfloat16))


def test_virtual_target_sizing_uses_new_page_bytes(shim_module):
    shim, *_ = shim_module
    runner = SimpleNamespace(
        get_kv_cache_spec=lambda: {"a": SimpleNamespace(page_size_bytes=128), "b": SimpleNamespace(page_size_bytes=256)}
    )
    assert shim.kv_virtual_bytes(runner, 8) == 3072


def test_asymmetric_rank_plans_are_refused():
    src, *_ = pool("C")
    dst, *_ = pool("BLNHC")
    a, b = opened(src, dst), opened(src, dst)
    b["target_chunks"] = [64]
    with pytest.raises(AssertionError, match="different KV wave plans"):
        upgrade._wave_plan([a, b], [1, 2])


def test_translation_collectives_and_phase_log(tmp_path, monkeypatch):
    monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})

    async def run():
        src, *_ = pool("P")
        dst, *_ = pool("BLNHC")
        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "verify_kv": True})
        r.engine = Engine("old", events)

        async def call(kind, method, *args):
            events.append(("new", method))
            if method == "veer_xlate_open":
                return [{"ok": True, **opened(src, dst, (256 << 20) + 1024)}]
            if method == "veer_xlate_prepare":
                return [{"ok": True, "free_bytes": (256 << 20) + 1024}]
            if method == "veer_xlate_copy":
                return [{"ok": True, "bytes": len(args[1]) * 256}]
            return [True]

        records = [{"blocks": [1, 2, 5], "more": []}]
        await upgrade._prepare_translation(r, SimpleNamespace(call=call))
        events.clear()
        assert await upgrade._translate(r, SimpleNamespace(call=call), records) == records
        assert events[0] == ("old", "veer_drop_kv")
        assert events[1] == ("new", "veer_xlate_check_source")
        assert events[-1] == ("new", "veer_xlate_close")
        phases = [json.loads(s) for s in (tmp_path / "router_phases.jsonl").read_text().splitlines()]
        assert phases[0]["phase"] == "xlate_open" and not phases[0]["in_pause"]
        assert phases[-1]["phase"] == "xlate_done"
        waves = [p for p in phases if p["phase"] == "xlate_wave"]
        assert sum(p["blocks"] for p in waves) == 3 and sum(p["bytes"] for p in waves) == 768
        assert all(p["seconds"] >= 0 for p in waves)

    asyncio.run(run())


def test_router_translate_role_inherits_attach_startup(tmp_path, monkeypatch):
    import veer.router as router

    seen = {}

    def engine(version, port, args, env, log, **kw):
        seen.update(args=args, env=env)
        return object()

    monkeypatch.setattr(router, "Engine", engine)
    r = Router(
        {
            "log_dir": str(tmp_path),
            "gpu": "a",
            "port": 9000,
            "driver_ports": [9001, 9002],
            "engine_args": {"num_gpu_blocks_override": 8},
            "roles": {
                "attach": {
                    "engine_args": {"gpu_memory_utilization": 0.01},
                    "env": {"VEER_ROLE": "attach", "VLLM_KV_CACHE_LAYOUT": "BLNHC"},
                }
            },
        }
    )
    r.start_engine("0.29.0", "attach-translate")
    assert seen["args"]["load_format"] == "veer" and seen["args"]["gpu_memory_utilization"] == 0.01
    assert seen["env"]["VEER_ROLE"] == "attach-translate"
    assert seen["env"]["VEER_GATE"] == "http://127.0.0.1:9000"
    assert seen["env"]["VLLM_KV_CACHE_LAYOUT"] == "BLNHC"


@pytest.fixture(autouse=True)
def _reserve_256(monkeypatch):
    monkeypatch.setenv("VEER_XLATE_RESERVE_MIB", "256")


def test_kill_precedes_marker_snapshot_even_with_late_rank(tmp_path, monkeypatch):
    async def run():
        events, released = [], [False]
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "engine_args": {}})
        r.translating = True
        old, new, replacement = [Engine(n, events) for n in ("old", "new", "replay")]
        r.engine = old

        async def kill():
            released[0] = True
            new.dead = True
            events.append(("new", "kill"))

        new.kill = kill

        async def freeze(r):
            r.hold()
            return []

        async def adopt(*a):
            r.xlate_dropped = True
            raise RuntimeError("rank 0 failed")

        async def replay(r, n):
            assert n.dead
            return replacement

        def keeper_call(r, op, **kw):
            if op == "get":
                events.append(("keeper", "snapshot"))
                return [{"value": released[0]}]
            return [{}]

        monkeypatch.setattr(upgrade, "_freeze", freeze)
        monkeypatch.setattr(upgrade, "_adopt", adopt)
        monkeypatch.setattr(upgrade, "_replay_translation", replay)
        monkeypatch.setattr(upgrade, "_keeper", keeper_call)
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        monkeypatch.setattr(upgrade, "_discard_translation", lambda r: None)
        assert await upgrade._pause(r, old, new, True)
        assert events.index(("new", "kill")) < events.index(("keeper", "snapshot"))
        assert ("old", "veer_unfreeze") not in events
        assert r.engine is replacement

    asyncio.run(run())


def test_restore_refuses_missing_source(worker_module):
    w = worker_module.VeerWorker()
    w.kv_desc = {"layers": [{"alloc": 0}]}
    w.keeper = SimpleNamespace(call=lambda *a, **kw: {"live": [0], "size": 256, "chunk": 128})
    w.pools = {
        "kv_cache": SimpleNamespace(
            records=[(0, 256, 7, 100)], ids={100: 7}, mappings={100: SimpleNamespace(map_keeper=lambda *a, **kw: None)}
        )
    }
    with pytest.raises(AssertionError, match="source"):
        w.veer_restore_kv()


def test_plan_once_for_equal_ranks(monkeypatch):
    import veer.kvxlate as package

    src, *_ = pool("P")
    dst, *_ = pool("BLNHC")
    real, calls = package.plan_waves, []

    def plan(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(package, "plan_waves", plan)
    upgrade._wave_plan([opened(src, dst)] * 4, list(range(src.num_blocks)))
    assert len(calls) == 1


def test_zero_copy_exact_concatenation_and_refusals():
    src, *_ = pool("C")
    dst, *_ = pool("LBNHC")
    remap = chunk_remap(src, [128, 128], dst, [128])
    assert len(remap) == sum(src.allocation_bytes) // 128
    assert remap[0] == (0, 0, 0, 0)
    other, *_ = pool("BLNHC")
    assert chunk_remap(src, [128, 128], other, [128]) is None
    assert chunk_remap(src, [2048, 2048], dst, [2048]) is None


def test_keeper_chunk_transfer_no_allocation(keeper):
    a = keeper.alloc("kv", 256, 128)
    b = keeper.alloc("kv", 256, 128, backed=False)
    keeper.commit_move(
        keeper.prepare_move([((a["id"], 0), (b["id"], 0)), ((a["id"], 1), (b["id"], 1))], "released")["token"]
    )
    assert keeper.info(a["id"])["live"] == []
    assert keeper.info(b["id"])["live"] == [0, 1]
    assert len(keeper.created) == 2 and keeper.get("released")["value"]
    keeper.free(a["id"])
    assert not keeper.freed
    keeper.free(b["id"])
    assert len(keeper.freed) == 2


def test_rpc_watchdog():
    async def run():
        async def hang(*a):
            await asyncio.Event().wait()

        r = SimpleNamespace(config={"gpu": "a", "pause_timeout_s": 0.01})
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(upgrade._rpc(r, SimpleNamespace(call=hang), "hang"), 0.2)

    async def timed():
        import time

        t = time.monotonic()
        await run()
        assert time.monotonic() - t < 0.1

    asyncio.run(timed())


def test_replay_remaps_physically_live_but_scratch_chunks(worker_module):
    events = []
    w = worker_module.VeerWorker()
    w.xlate_maps = []
    w.keeper = SimpleNamespace(
        call=lambda op, **kw: {"value": []} if op == "get" else {"size": 256, "chunk": 128, "live": [0]}
    )
    m = SimpleNamespace(keeper_chunks={}, pieces={0: (128, None, False), 128: (128, None, False)})
    w.pools = {
        "kv_cache": SimpleNamespace(
            records=[(0, 256, 7, 100)],
            mappings={100: m},
            restore_chunks=lambda xs, id, **kw: events.append((id, xs, kw)),
            assert_backed=lambda: None,
        )
    }
    assert w.veer_xlate_close(True)
    assert events[0][1] == [0, 1]


def test_restore_zeroes_created_ranges(monkeypatch):
    import veer.client as c

    events = []
    m = SimpleNamespace(va=100, size=256, map_keeper=lambda *a, **kw: events.append("map"))
    p = object.__new__(KeeperPool)
    p.chunk = 128
    p.ids = {100: 7}
    p.mappings = {100: m}
    p.keeper = SimpleNamespace(call=lambda *a, **kw: events.append("create"))
    monkeypatch.setattr(c, "tensor_at", lambda va, n: SimpleNamespace(zero_=lambda: events.append(("zero", va, n))))
    p.restore_chunks([0, 1], id=7, zero=True)
    assert events == ["create", "map", ("zero", 100, 128), ("zero", 228, 128)]


def test_publish_clears_staging_metadata(worker_module, keeper):
    events = []
    w = worker_module.VeerWorker()

    def call(op, **kw):
        events.append(op)
        return getattr(keeper, op)(**kw)

    w.keeper = SimpleNamespace(call=call)
    w.pools = {"kv_cache": SimpleNamespace(records=[], assert_backed=lambda: None)}
    w.kv_desc = {}
    w.veer_xlate_publish()
    assert events == ["publish_translation"] and keeper.get("pool/kv_cache_new")["value"] == []


def test_initial_keeper_failure_is_recovered(tmp_path, monkeypatch):
    async def run():
        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "engine_args": {}})
        r.translating = True
        old, new = Engine("old", events), Engine("new", events)
        r.engine = old

        def fail(*a, **kw):
            raise RuntimeError("keeper unavailable")

        monkeypatch.setattr(upgrade, "_keeper_one", fail)
        monkeypatch.setattr(upgrade, "_keeper", lambda *a, **kw: [{"value": False}])
        monkeypatch.setattr(upgrade, "_discard_translation", lambda r: None)
        assert not await upgrade._pause(r, old, new, True)
        assert new.dead and r.resumed.is_set()

    asyncio.run(run())


def test_retire_logs_each_allocation(tmp_path, monkeypatch):
    async def run():
        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        r.translating = True
        r.xlate_sources = [[(0, 128, 7, 100), (1, 128, 8, 200)]]
        old = Engine("old", events)
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {})
        await upgrade._retire(r, old)
        import json

        rows = [json.loads(x) for x in (tmp_path / "router_phases.jsonl").read_text().splitlines()]
        assert [x["id"] for x in rows if x["phase"] == "kv_allocation_freed"] == [7, 8]

    asyncio.run(run())


VLLM = Path(os.environ.get("VLLM_CLONE", Path(__file__).resolve().parents[1] / "vllm"))
needs_clone = pytest.mark.skipif(not (VLLM / ".git").exists(), reason="needs a vLLM git clone (VLLM_CLONE)")


def tagged_definition(tag, path, name, namespace):
    source = subprocess.check_output(["git", "show", f"{tag}:{path}"], cwd=VLLM, text=True)
    node = next(n for n in ast.parse(source).body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
    code = ast.Module(body=[node], type_ignores=[])
    exec(compile(code, path, "exec"), namespace)
    return namespace[name]


@needs_clone
@pytest.mark.parametrize("tag", ["v0.25.1", "v0.26.0", "v0.28.0", "v0.29.0"])
def test_actual_embedding_method_is_supported(shim_module, monkeypatch, tag):
    from torch import nn
    from types import ModuleType
    import sys

    ns = {
        "QuantizeMethodBase": object,
        "torch": torch,
        "LinearBase": object,
        "VocabParallelEmbedding": object,
        "Parameter": nn.Parameter,
        "set_weight_attrs": lambda *a: None,
    }
    cls = tagged_definition(
        tag, "vllm/model_executor/layers/vocab_parallel_embedding.py", "UnquantizedEmbeddingMethod", ns
    )
    mod = ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    mod.UnquantizedEmbeddingMethod = cls
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    m = nn.Module()
    m.quant_method = cls()
    shim_module[0].rebuild_older_state(m, SimpleNamespace(dtype=torch.bfloat16))


def test_fp8_refusal_names_kernel(shim_module):
    from torch import nn

    shim, Linear, *_ = shim_module
    m = nn.Module()
    method = Linear()
    method.block_quant = True
    method.fp8_linear = type("CutlassFp8BlockScaledMMKernel", (), {})()
    m.quant_method = method
    with pytest.raises((AssertionError, ValueError), match="CutlassFp8BlockScaledMMKernel"):
        shim.rebuild_older_state(m, SimpleNamespace(dtype=torch.bfloat16))


@needs_clone
def test_linear_backend_normalization():
    from veer.driver import engine_options

    for v in ("0.28.0", "0.29.0"):
        assert engine_options({"linear_backend": "triton"}, v) == {"kernel_config": {"linear_backend": "triton"}}
        for tag in ("v0.28.0", "v0.29.0"):
            text = subprocess.check_output(["git", "show", f"{tag}:vllm/config/kernel.py"], cwd=VLLM, text=True)
            assert "linear_backend: LinearBackend" in text


@needs_clone
def test_025_step_logger_actual_stats(tmp_path, monkeypatch):
    import dataclasses
    from veer.driver import step_logger

    ns = {
        "dataclass": dataclasses.dataclass,
        "field": dataclasses.field,
        "Any": object,
        "PrefixCacheStats": type("PrefixCacheStats", (), {}),
        "SpecDecodingStats": object,
        "CUDAGraphStat": object,
        "PerfStats": object,
        "KVCacheEvictionEvent": object,
    }
    cls = tagged_definition("v0.25.1", "vllm/v1/metrics/stats.py", "SchedulerStats", ns)
    step_logger(str(tmp_path / "steps"))(None).record(cls(), None)


def test_kv_events_refused_before_handoff():
    from veer.vllm_adapter.preflight import handoff_reasons

    assert handoff_reasons({"kv_events_config": {"enable_kv_cache_events": True}})
    assert not handoff_reasons({"kv_events_config": {"enable_kv_cache_events": False}})


def test_spoofed_attention_scalar_is_not_synthesized():
    m = torch.nn.Module()
    m.attn_backend = object()
    m.kv_cache_dtype = "auto"
    m.register_buffer("_q_scale", torch.empty((), device="meta"))
    assert kv.weight_mismatches(m, {}) == ["_q_scale: not in the weight table"]
    assert not kv.materialize_scales(m, {}, "cpu", {"_q_scale": torch.tensor(1.0)})


def test_preflight_sees_explicit_target_layout(monkeypatch):
    m = torch.nn.Module()
    m.attn_backend = SimpleNamespace(get_name=lambda: "FLASH_ATTN")
    m.kv_cache_dtype = "auto"

    def unresolved():
        raise ValueError("not in engine core")

    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "BLNHC")
    assert kv.kv_semantics(m, SimpleNamespace(get_resolved_kv_cache_layout=unresolved))["layout"] == "BLNHC"


@interpreted
def test_fused_verifier_detects_corruption():
    from veer.kvxlate.kernel import prepare_translation
    from veer.vllm_adapter.verify import Verifier

    src, sb, *_ = pool("P")
    dst, db, *_ = pool("BLNHC")
    for t in sb:
        t.uniform_(-1, 1)
    prepared = prepare_translation(
        src, torch.tensor([t.data_ptr() for t in sb]), dst, torch.tensor([t.data_ptr() for t in db]), [1, 5], [1, 5]
    )
    wave = prepared.prepare_wave()
    wave.run()
    v = Verifier(prepared)
    v.run(wave)
    off = dst.base[0][0] // 2 + dst.strides[0][0][0]
    db[0].view(torch.int16).flatten()[off] ^= 1
    with pytest.raises(AssertionError, match="differs"):
        v.run(wave)


def test_terminal_delivery_survives_cancellation(tmp_path):
    from veer.router import Req
    import json

    async def run():
        entered, finish = asyncio.Event(), asyncio.Event()
        wire = []

        async def write(data):
            wire.append(json.loads(data))
            entered.set()
            await finish.wait()

        class Content:
            def __aiter__(self):
                return self

            async def __anext__(self):
                if getattr(self, "sent", False):
                    raise StopAsyncIteration
                self.sent = True
                return b'{"t":[2],"done":true}'

        class Response:
            content = Content()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                pass

        engine = SimpleNamespace(url="", session=SimpleNamespace(post=lambda *a, **kw: Response()))
        r = Router({"log_dir": str(tmp_path)})
        r.upgrading = True
        q = Req("r", [1], 8, 0, None, False, SimpleNamespace(write=write))
        task = asyncio.create_task(r._stream(engine, q))
        await entered.wait()
        task.cancel()
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
        assert q.done and q.out == [2] and wire == [{"t": [2]}]

    asyncio.run(run())


def test_completed_buffered_outputs_are_in_freeze_boundary():
    from veer.driver import OutputJournal

    journal = OutputJournal()
    journal.start({"request_id": "a#0", "prompt_token_ids": [1]})
    assert journal.boundary([]) is None
    journal.append("a#0", [2], True)
    records = journal.boundary([])
    assert records == [
        {"id": "a#0", "prompt": [1], "output": [2], "done": True, "computed": 0, "blocks": [], "more": []}
    ]
    journal.ack(["a#0"])
    assert journal.boundary([]) == []


def test_prepare_decides_budget_before_freeze(tmp_path, monkeypatch):
    async def run():
        src, *_ = pool("P")
        dst, *_ = pool("BLNHC")
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "engine_args": {}})
        r.compat = {"weights": [], "kv": [], "kv_translate": ["axes"]}
        events = []
        old, new = Engine("old", events), Engine("new", events)
        r.engine = old

        async def attach(*a):
            return new, None

        async def warm(*a):
            pass

        async def call(kind, method, *args):
            if method == "veer_xlate_open":
                return [{"ok": True, **opened(src, dst, 256 * 1024**2 + 1)}]
            return True

        async def cold(*a):
            events.append("cold")

        new.call = call
        monkeypatch.setattr(upgrade, "_attach", attach)
        monkeypatch.setattr(upgrade, "_warm", warm)
        monkeypatch.setattr(upgrade, "cold", cold)
        monkeypatch.setattr(upgrade, "_keeper", lambda *a, **kw: [])
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        await upgrade.shadow(r)
        assert events == [("new", "kill"), "cold"] and not r.upgrading
        assert "preparation failed" in (tmp_path / "router_phases.jsonl").read_text()

    asyncio.run(run())


def test_live_slice_executes_empty_boundary_waves_without_replanning(tmp_path, monkeypatch):
    async def run():
        import veer.kvxlate as package

        src, *_ = pool("P")
        dst, *_ = pool("BLNHC")
        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "verify_kv": False})
        r.engine = Engine("old", events)

        async def call(kind, method, *args):
            events.append((method, args))
            if method == "veer_xlate_open":
                return [{"ok": True, **opened(src, dst, (256 << 20) + 1024)}]
            if method == "veer_xlate_prepare":
                return [{"ok": True, "free_bytes": (256 << 20) + 1024}]
            if method == "veer_xlate_copy":
                return [{"ok": True, "bytes": len(args[1]) * 256}]
            return [True]

        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        new = SimpleNamespace(call=call)
        await upgrade._prepare_translation(r, new)
        monkeypatch.setattr(package, "plan_waves", lambda *a, **kw: pytest.fail("planner in pause"))
        events.clear()
        await upgrade._translate(r, new, [])
        copies = [a for method, a in events if method == "veer_xlate_copy"]
        assert copies[0][1] == copies[-1][1] == ()
        assert copies[-1][2]
        names = [m for m, a in events if m in ("veer_xlate_copy", "veer_xlate_release")]
        assert names == ["veer_xlate_copy", "veer_xlate_release"] * len(copies)

    asyncio.run(run())


def test_partial_recreate_replay_maps_and_zeroes_every_chunk(keeper, worker_module, monkeypatch):
    import veer.client as c

    aid = keeper.alloc("kv", 256, 128, backed=False)["id"]
    events = []

    class Map:
        va = 100
        size = 256
        keeper_chunks = {}

        def map_keeper(self, k, id, indices, replace):
            self.keeper_chunks.update({i * 128: (id, i) for i in indices})

    m = Map()
    p = object.__new__(KeeperPool)
    p.chunk = 128
    p.ids = {100: aid}
    p.mappings = {100: m}
    p.records = [(0, 256, aid, 100)]
    p.keeper = SimpleNamespace(call=lambda op, **kw: getattr(keeper, op)(**kw))
    create = c.vmm.create

    def fail(size, device):
        if keeper.info(aid)["live"]:
            raise RuntimeError("OOM second chunk")
        return create(size, device)

    monkeypatch.setattr(c.vmm, "create", fail)
    with pytest.raises(RuntimeError, match="OOM"):
        p.restore_chunks([0, 1], id=aid, zero=True)
    assert keeper.info(aid)["live"] == [0] and not m.keeper_chunks
    monkeypatch.setattr(c.vmm, "create", create)
    monkeypatch.setattr(c, "tensor_at", lambda va, n: SimpleNamespace(zero_=lambda: events.append(va)))
    w = worker_module.VeerWorker()
    w.xlate_maps = []
    w.pools = {"kv_cache": p}
    w.keeper = p.keeper
    assert w.veer_xlate_close(True)
    assert m.keeper_chunks == {0: (aid, 0), 128: (aid, 1)} and events == [100, 228]
    w.kv_desc = {}
    w.veer_xlate_publish()
    assert keeper.get("pool/kv_cache_new")["value"] == []


def test_publication_rejects_wrong_or_scratch_mapping(keeper, worker_module):
    aid = keeper.alloc("kv", 128, 128)["id"]
    p = object.__new__(KeeperPool)
    p.records = [(0, 128, aid, 100)]
    p.ids = {100: aid}
    p.mappings = {100: SimpleNamespace(keeper_chunks={})}
    p.keeper = SimpleNamespace(call=lambda op, **kw: getattr(keeper, op)(**kw))
    w = worker_module.VeerWorker()
    w.pools = {"kv_cache": p}
    w.keeper = p.keeper
    w.kv_desc = {}
    with pytest.raises(AssertionError, match="scratch"):
        w.veer_xlate_publish()
    assert "pool/kv_cache" not in keeper.meta


def test_attention_allowlist_checks_class_kind_shape_dtype_transition(monkeypatch):
    m = attention(monkeypatch)
    assert kv.scale_adapter(m, "_q_scale")
    m._q_scale = torch.empty((), dtype=torch.bfloat16)
    assert not kv.scale_adapter(m, "_q_scale")
    m._q_scale = torch.empty(2)
    assert not kv.scale_adapter(m, "_q_scale")
    m._buffers.pop("_q_scale")
    m.register_parameter("_q_scale", torch.nn.Parameter(torch.empty(())))
    assert not kv.scale_adapter(m, "_q_scale")
    m = attention(monkeypatch)
    kv.scale_context(m, "0.1.0", "0.31.0")
    assert not kv.scale_adapter(m, "_q_scale")


def test_completed_freeze_record_never_continues_after_resume(tmp_path, monkeypatch):
    import veer.router as module

    async def run():
        wire = []

        class Resp:
            async def prepare(self, r):
                pass

            async def write(self, data):
                wire.append(data)

        monkeypatch.setattr(module.web, "StreamResponse", Resp)
        r = Router({"log_dir": str(tmp_path)})
        r.admit.set()
        r.engine = object()
        first = asyncio.Event()
        calls = []

        async def stream(engine, q):
            calls.append(1)
            first.set()
            await asyncio.Event().wait()

        r._stream = stream

        async def body():
            return {"request_id": "a", "prompt_token_ids": [1], "max_tokens": 8}

        task = asyncio.create_task(r.generate(SimpleNamespace(json=body)))
        await first.wait()
        r.hold()
        r.interrupt()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        q = r.reqs["a"]
        q.done = True
        await q.emit([2])
        r.release()
        await asyncio.wait_for(task, 0.1)
        assert len(calls) == 1 and wire[-1] == b'{"done": true}\n'

    asyncio.run(run())


def test_event_enabled_injection_refuses_before_touch(shim_module):
    core = SimpleNamespace(
        scheduler=SimpleNamespace(
            kv_cache_manager=SimpleNamespace(block_pool=SimpleNamespace(enable_kv_cache_events=True))
        ),
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(block_size=16)),
    )
    with pytest.raises(AssertionError, match="KV events"):
        shim_module[0].veer_inject(core, [])


def test_preflight_e1_selects_translate_with_target_env(monkeypatch):
    import contextlib
    import sys
    from types import ModuleType
    from veer.vllm_adapter import preflight

    _, _, old_desc, old_records = pool("LBNHC")
    old_desc["semantics"]["layout"] = "LBNHC"
    model = torch.nn.Module()
    model.attn_backend = SimpleNamespace(get_name=lambda: "FLASH_ATTN")
    model.kv_cache_dtype = "auto"

    def unresolved():
        raise ValueError("unresolved")

    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=4, num_gpu_blocks_override=8, get_resolved_kv_cache_layout=unresolved),
        model_config=SimpleNamespace(dtype=torch.bfloat16, quantization=None),
    )
    metadata = {
        "weight_table": {},
        "kv_descriptor": old_desc,
        "pool/kv_cache": old_records,
        "weight_image_version": "0.30.0",
    }
    monkeypatch.setattr(
        preflight, "Keeper", lambda rank: SimpleNamespace(call=lambda op, **kw: {"value": metadata[kw["key"]]})
    )
    monkeypatch.setattr(
        preflight,
        "load_shim",
        lambda: SimpleNamespace(
            meta_build=lambda device: contextlib.nullcontext(),
            set_default_torch_dtype=lambda dtype: contextlib.nullcontext(),
            weight_state=lambda model: {},
            older_weight_reasons=lambda *a: [],
            kv_geometry=lambda model: [(2, 4)] * 2,
        ),
    )

    def module(name, **attrs):
        mod = ModuleType(name)
        vars(mod).update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    module("vllm", __version__="0.31.0")
    module("vllm.config", set_current_vllm_config=lambda config: contextlib.nullcontext())
    module("vllm.engine.arg_utils", AsyncEngineArgs=lambda **kw: SimpleNamespace(create_engine_config=lambda: config))
    module("vllm.model_executor.model_loader.utils", initialize_model=lambda **kw: model)
    module("vllm.utils.torch_utils", set_default_torch_dtype=lambda dtype: contextlib.nullcontext())
    module(
        "vllm.distributed",
        ensure_model_parallel_initialized=lambda *a, **kw: None,
        init_distributed_environment=lambda *a, **kw: None,
    )
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "BLNHC")
    verdict = preflight.check_rank({}, 0, 1, 1234)
    assert not verdict["weights"] and not verdict["kv"] and verdict["kv_translate"]
    assert upgrade._reuse(SimpleNamespace(compat=verdict))[0] == "translate"


def pool_layouts(case, blocks, chunk, *, layers=48, heads=1):
    """Per-rank MoE geometry: 48 layers, TP4 -> one KV head, bf16 KV."""
    from veer.kvxlate import KVLayout

    n, h, d = 16, heads, 128
    block_bytes = n * h * 2 * d * 2
    layer_bytes = blocks * block_bytes
    rounded = lambda size: -(-size // chunk) * chunk

    def layout(family):
        separate = family == "C"
        interleaved = family == "BLNHC"
        return KVLayout(
            layers,
            blocks,
            n,
            h,
            d,
            "bfloat16",
            [rounded(layer_bytes)] * layers if separate else [rounded(layer_bytes * layers)],
            [[i, i] if separate else [0, 0] for i in range(layers)],
            [
                [(i * block_bytes if interleaved else 0 if separate else i * layer_bytes) + k * d * 2 for k in range(2)]
                for i in range(layers)
            ],
            [[[n * h * 2 * d * (layers if interleaved else 1), h * 2 * d, 2 * d, 1, 0]] * 2 for _ in range(layers)],
            [[1, 1] for _ in range(layers)],
        )

    return (layout("LBNHC"), layout("BLNHC")) if case == "e1" else (layout("C"), layout("LBNHC"))


@pytest.mark.parametrize("case", ["e1", "e2"])
def test_prepare_merges_large_plans_within_running_budget(tmp_path, monkeypatch, case):
    async def run():
        from veer.kvxlate.waves import _bytes

        chunk, budget = 2 << 20, 389 << 20
        src, dst = pool_layouts(case, 33234, chunk)
        data = dict(
            source=src.to_dict(),
            target=dst.to_dict(),
            source_chunks=[chunk] * len(src.allocation_bytes),
            target_chunks=[chunk],
            free_bytes=budget + (256 << 20),
        )
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        prepared = []

        async def call(kind, method, *args):
            if method == "veer_xlate_open":
                return [{"ok": True, **data}]
            if method == "veer_xlate_prepare":
                prepared.extend(args[0])
                return [{"ok": True, "free_bytes": data["free_bytes"]}]
            return [True]

        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        await upgrade._prepare_translation(r, SimpleNamespace(call=call))
        assert len(r.xlate_plan.waves) <= 50
        assert prepared == [list(w.block_ids) for w in r.xlate_plan.waves]
        assert [b for w in prepared for b in w] == list(range(src.num_blocks))
        balance = peak = 0
        created = set()
        freed = set()
        for w in r.xlate_plan.waves:
            assert not created.intersection(w.target_chunks) and not freed.intersection(w.source_chunks)
            created.update(w.target_chunks)
            freed.update(w.source_chunks)
            balance += _bytes(dst, data["target_chunks"], w.target_chunks)
            peak = max(peak, balance)
            assert balance <= budget
            balance -= _bytes(src, data["source_chunks"], w.source_chunks)
        assert peak == r.xlate_plan.peak_extra_bytes
        assert balance == sum(dst.allocation_bytes) - sum(src.allocation_bytes)
        assert len(created) == sum(dst.allocation_bytes) // chunk
        assert len(freed) == sum(src.allocation_bytes) // chunk

    asyncio.run(run())


def test_slice_skips_only_waves_without_blocks_or_chunks(tmp_path, monkeypatch):
    from veer.kvxlate import Wave, WavePlan

    r = SimpleNamespace(
        xlate_plan=WavePlan(
            [
                Wave((0,), ((0, 0),), ((0, 0),)),
                Wave((1,), ((0, 1),), ((0, 1),)),
                Wave((2,), (), ()),
                Wave((3,), ((0, 2),), ((0, 2),)),
            ],
            1,
        ),
        xlate_uses=[{(0, 0): (0, 0), (0, 1): (1, 1), (0, 2): (2, 3)}] * 2,
    )
    sliced = upgrade._slice_plan(r, [0, 2])
    assert [i for i, w in sliced] == [-1, 0, 2, 3, -1]
    assert all(w.block_ids or w.source_chunks or w.target_chunks for _, w in sliced)
    assert len(upgrade._slice_plan(r, [])) == 2


def test_wave_rpc_timings(tmp_path, monkeypatch):
    import json

    async def run():
        src, *_ = pool("P")
        dst, *_ = pool("BLNHC")
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        r.engine = Engine("old", [])

        async def call(kind, method, *args):
            if method == "veer_xlate_open":
                return [{"ok": True, **opened(src, dst)}]
            if method == "veer_xlate_prepare":
                return [{"ok": True, "free_bytes": opened(src, dst)["free_bytes"]}]
            if method == "veer_xlate_copy":
                return [{"ok": True, "bytes": len(args[1]) * 256}]
            return [True]

        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        new = SimpleNamespace(call=call)
        await upgrade._prepare_translation(r, new)
        await upgrade._translate(r, new, [{"blocks": [1, 3, 5], "more": []}])
        rows = [json.loads(s) for s in (tmp_path / "router_phases.jsonl").read_text().splitlines()]
        waves = [p for p in rows if p["phase"] == "xlate_wave"]
        assert next(p for p in rows if p["phase"] == "xlate_copy_plan")["waves"] == len(waves)
        assert all(0 <= p["copy_rpc_s"] + p["release_rpc_s"] <= p["seconds"] for p in waves)

    asyncio.run(run())


@interpreted
@pytest.mark.parametrize("verify", [False, True])
def test_sparse_wave_uses_one_translation_launch(worker_module, monkeypatch, verify):
    from veer.kvxlate.kernel import PreparedWave
    from veer.kvxlate.reference import logical

    src, sb, *_ = pool("P")
    dst, db, *_ = pool("BLNHC")
    for t in sb:
        t.uniform_(-1, 1)
    for t in db:
        t.fill_(77)
    w = worker_module.VeerWorker()
    w.xlate_src, w.xlate_dst = src, dst
    w.xlate_sb = torch.tensor([t.data_ptr() for t in sb])
    w.xlate_db = torch.tensor([t.data_ptr() for t in db])
    w.pools = {"kv_cache": SimpleNamespace()}
    w.veer_xlate_prepare([[7], [6, 0, 5, 1, 4, 2, 3]], verify)
    launches = []
    run = PreparedWave.run

    def counted(wave, **kw):
        launches.append(wave)
        return run(wave, **kw)

    monkeypatch.setattr(PreparedWave, "run", counted)
    ids = [6, 5, 4, 3]
    w.veer_xlate_copy(1, ids, [])
    assert len(launches) == 1
    assert torch.equal(logical(src, sb, ids), logical(dst, db, ids))
    assert (logical(dst, db, [0, 1, 2, 7]) == 77).all()


@pytest.mark.parametrize("events", [True, '{"enable_kv_cache_events": true}'])
def test_explicit_translate_role_events_refused_before_prepare(tmp_path, monkeypatch, events):
    async def run():
        r = Router(
            {
                "log_dir": str(tmp_path),
                "gpu": "a",
                "engine_args": {"num_gpu_blocks_override": 8},
                "roles": {
                    "attach": {"engine_args": {"kv_events_config": {"enable_kv_cache_events": False}}},
                    "attach-translate": {
                        "engine_args": {
                            "kv_events_config": {"enable_kv_cache_events": True} if events is True else events
                        }
                    },
                },
            }
        )
        r.compat = {"weights": [], "kv": [], "kv_translate": ["placement"]}
        r.engine = Engine("old", [])
        calls = []

        async def attach(*a):
            calls.append("attach")
            return None, "unexpected startup"

        async def cold(*a):
            calls.append("cold")

        monkeypatch.setattr(upgrade, "_attach", attach)
        monkeypatch.setattr(upgrade, "cold", cold)
        monkeypatch.setattr(upgrade, "_keeper", lambda *a, **kw: calls.append("keeper"))
        monkeypatch.setattr(upgrade, "_discard_translation", lambda r: None)
        await upgrade.shadow(r)
        assert calls == ["cold"]
        assert "KV events enabled" in (tmp_path / "router_phases.jsonl").read_text()

    asyncio.run(run())


@pytest.mark.parametrize("remap", [False, True])
def test_queued_keeper_release_never_restores_old(tmp_path, monkeypatch, keeper, worker_module, remap):
    import os
    import socket
    import threading
    from veer import client
    from veer.keeper import send_msg, recv_msg
    from veer.kvxlate import Wave, WavePlan
    from veer.router import Req

    events = []
    pending = threading.Event()
    proceed = threading.Event()
    sendall = socket.socket.sendall
    monkeypatch.setattr(socket.socket, "sendall", lambda sock, data: sendall(sock, data) if data else None)
    lock = threading.Lock()

    class DelayedLock:
        def __enter__(self):
            if threading.current_thread().name == "queued-release":
                pending.set()
                assert proceed.wait(2), "test did not drain queued release"
            lock.acquire()

        def __exit__(self, *args):
            lock.release()

    keeper.lock = DelayedLock()
    aid = keeper.alloc("kv", 256, 128)["id"]
    bid = keeper.alloc("kv", 256, 128, backed=False)["id"]
    source = [(0, 256, aid, 100)]
    target = [(0, 256, bid, 400)]
    keeper.put("pool/kv_cache", source)
    conn, server = socket.socketpair()
    conn.settimeout(2)
    thread = threading.Thread(target=keeper.serve, args=(server,), name="queued-release", daemon=True)
    thread.start()
    drained = []

    def drain():
        if drained:
            return
        proceed.set()
        reply, _ = recv_msg(conn)
        assert reply["ok"]
        drained.append(True)
        events.append("queued release executes")

    def call(op, **kw):
        result = getattr(keeper, op)(**kw)
        if op == "info":
            events.append("source validated complete")
        return result

    def export(id, indices=None):
        drain()
        return keeper.export(id, indices)

    monkeypatch.setattr(client.vmm, "export_fd", lambda h: os.open("/dev/null", os.O_RDONLY))
    monkeypatch.setattr(client.vmm, "import_fd", lambda fd: fd)
    monkeypatch.setattr(client.vmm, "map", lambda *a: None)
    monkeypatch.setattr(client.vmm, "unmap", lambda *a: None)
    mapping = Mapping(100, 256, 0)
    mapping.map_scratch(128)
    w = worker_module.VeerWorker()
    w.kv_desc = {"layers": [{"alloc": 0}]}
    w.keeper = SimpleNamespace(call=call, export=export)
    w.pools = {"kv_cache": SimpleNamespace(records=source, ids={100: aid}, mappings={100: mapping})}

    async def run():
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "engine_args": {}})
        r.translating = True
        r.xlate_targets = [target]
        r.xlate_remap = [(0, 0, 0, 0), (0, 1, 0, 1)] if remap else None
        r.xlate_budget = 256
        r.xlate_plan = WavePlan([Wave((0,), (), ((0, 0),))], 0)
        r.xlate_uses = [{(0, 0): (0, 0)}, {(0, 0): (0, 0)}]
        old, new, replacement = [Engine(name, events) for name in ("old", "new", "replay")]
        r.engine = old
        q = Req("saved", [11], 4, 0, None, False, None)
        q.out = [12]
        r.reqs[q.id] = q

        async def freeze(router):
            router.hold()
            return [{"blocks": [0], "more": []}]

        async def old_call(kind, method, *args):
            events.append(("old", method))
            if method == "veer_restore_kv":
                return [w.veer_restore_kv()]
            return [True] if kind == "rpc" else True

        async def new_call(kind, method, *args):
            if method == "veer_xlate_copy":
                return [{"ok": True, "bytes": 128}]
            if method == "veer_xlate_release":
                if remap:
                    pairs = [((aid, 0), (bid, 0)), ((aid, 1), (bid, 1))]
                    msg = {"op": "commit_move", "token": keeper.prepare_move(pairs, "xlate_source_released")["token"]}
                else:
                    msg = {"op": "release_chunks", "id": aid, "indices": [0], "progress_key": "xlate_source_released"}
                send_msg(conn, msg)
                assert pending.wait(2)
                raise RuntimeError("worker killed with keeper release queued")
            return [True]

        async def start(router, role):
            assert role == "attach-weights" and old.dead and new.dead
            assert router.reqs[q.id] is q and q.prompt + q.out == [11, 12]
            return replacement

        def keeper_one(gpu, op, **kw):
            if op == "free":
                drain()
            result = getattr(keeper, op)(**kw)
            if op == "get" and kw["key"] == "xlate_source_released":
                events.append(("marker", result["value"]))
            return result

        old.call = old_call
        new.call = new_call
        monkeypatch.setattr(upgrade, "_freeze", freeze)
        monkeypatch.setattr(upgrade, "_keeper_one", keeper_one)
        monkeypatch.setattr(upgrade, "_start_new", start)
        result = await upgrade._pause(r, old, new, True)
        assert result and r.engine is replacement, (events, mapping.keeper_chunks)
        assert ("old", "veer_restore_kv") not in events and ("old", "veer_unfreeze") not in events
        assert r.xlate_release_dispatched
        assert ("new", "kill") in events and not any(e == ("marker", True) for e in events)

    try:
        asyncio.run(run())
    finally:
        proceed.set()
        conn.close()
        thread.join(2)
        assert not thread.is_alive()


@pytest.mark.parametrize(
    "src_size,ss,dst_size,ds,budget,counts,peak",
    [
        (12, 4, 18, 6, 10, [1, 1, 1], 10),
        (18, 6, 12, 4, 6, [1, 2], 6),
        (10, 4, 10, 4, 6, [1, 2], 6),
    ],
)
def test_merge_accounts_for_debt_credit_and_partial_chunks(src_size, ss, dst_size, ds, budget, counts, peak):
    from veer.xlate_plan import merge_waves
    from veer.kvxlate import Wave, WavePlan

    waves = [Wave((i,), ((0, i),), ((0, i),)) for i in range(3)]
    plan = merge_waves(
        WavePlan(waves, 0),
        SimpleNamespace(allocation_bytes=[src_size]),
        [ss],
        SimpleNamespace(allocation_bytes=[dst_size]),
        [ds],
        budget,
    )
    assert [len(w.block_ids) for w in plan.waves] == counts
    assert plan.peak_extra_bytes == peak


@pytest.mark.parametrize("budget,enabled", [(2049, True), (2048, False), (2047, False)])
def test_preback_uses_minimum_rank_budget_and_reserve(tmp_path, monkeypatch, budget, enabled):
    async def run():
        import json
        from veer.kvxlate.waves import _chunks

        src, *_ = pool("P")
        dst, *_ = pool("BLNHC")
        assert sum(dst.allocation_bytes) == 2048
        r = Router({"log_dir": str(tmp_path), "gpus": ["a", "b", "c", "d"]})
        free = [(256 << 20) + 8192] * 3 + [(256 << 20) + budget]
        calls = []

        async def call(kind, method, *args):
            calls.append((method, args))
            assert not r.upgrading
            if method == "veer_xlate_open":
                return [{"ok": True, **opened(src, dst, f)} for f in free]
            if method in ("veer_xlate_prepare", "veer_xlate_memory"):
                return [{"ok": True, "free_bytes": f} for f in free]
            return [True] * 4

        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        r.serving_growth_bytes = [0] * 4
        r.capture_serving_growth = lambda **kw: None
        new = SimpleNamespace(call=call)
        await upgrade._prepare_translation(r, new)
        assert not r.xlate_prebacked
        await upgrade._finalize_translation(r, new)
        assert r.xlate_prebacked is enabled
        backs = [args[0] for method, args in calls if method == "veer_xlate_preback"]
        assert backs == [sorted(_chunks(dst, [128]))] if enabled else not backs
        assert not any(method == "veer_xlate_release" for method, args in calls)
        rows = [json.loads(s) for s in (tmp_path / "router_phases.jsonl").read_text().splitlines()]
        event = next(p for p in rows if p["phase"] == "xlate_preback")
        assert event["budget_bytes"] == budget and event["enabled"] is enabled
        assert event["seconds"] >= 0 and event["in_pause"] is False
        if not enabled:
            assert "in-pause waves retained" in event["reason"]

    asyncio.run(run())


def test_rechecks_headroom_after_device_preparation(tmp_path, monkeypatch):
    async def run():
        src, *_ = pool("P")
        dst, *_ = pool("BLNHC")
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})

        async def call(kind, method, *args):
            if method == "veer_xlate_open":
                return [{"ok": True, **opened(src, dst)}]
            if method in ("veer_xlate_prepare", "veer_xlate_memory"):
                return [{"ok": True, "free_bytes": 256 << 20}]
            pytest.fail("must not allocate after headroom disappears")

        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        new = SimpleNamespace(call=call)
        with pytest.raises(ValueError, match="budget"):
            await upgrade._prepare_translation(r, new)
        assert not r.upgrading and not r.xlate_prebacked

    asyncio.run(run())


@pytest.mark.parametrize("live", [[], [1, 3, 5], list(range(8))])
def test_copy_only_pause_then_async_release_before_retire(tmp_path, monkeypatch, live):
    async def run():
        import json
        from veer.router import Req

        src, *_ = pool("P")
        dst, *_ = pool("BLNHC")
        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "engine_args": {}})
        r.translating = True
        old, new = Engine("old", events), Engine("new", events)
        r.engine = old
        wire = []

        async def write(data):
            wire.append(data)

        q = Req("a", [11], 8, 0, None, False, SimpleNamespace(write=write))
        q.out = [12]
        r.reqs[q.id] = q
        records = [
            {"id": "a#0", "prompt": [11], "output": [12, 13], "blocks": live, "more": [], "computed": 4 * len(live)}
        ]
        started, finish = asyncio.Event(), asyncio.Event()

        async def old_call(kind, method, *args):
            events.append(("old", method))
            if method == "veer_freeze":
                return records
            return [True]

        async def new_call(kind, method, *args):
            events.append(("new", method))
            if method == "veer_xlate_open":
                assert not r.upgrading
                return [{"ok": True, **opened(src, dst)}]
            if method in ("veer_xlate_prepare", "veer_xlate_memory"):
                return [{"ok": True, "free_bytes": opened(src, dst)["free_bytes"]}]
            if method == "veer_xlate_preback":
                assert not r.upgrading
            if method == "veer_xlate_copy":
                assert r.upgrading and ("old", "veer_freeze") in events
                assert not args[2] and list(args[1]) == live
                return [{"ok": True, "bytes": len(args[1]) * 256}]
            if method == "veer_inject":
                assert q.out == [12, 13]
                assert len(args[0]) == 1
                return {"records": 1}
            if method == "veer_xlate_release":
                assert r.engine is new and r.resumed.is_set() and r.xlate_release_dispatched
                assert len(args[0]) == len(set(args[0])) == 16
                started.set()
                await finish.wait()
            return [True] if kind == "rpc" else True

        old.call, new.call = old_call, new_call
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        r.serving_growth_bytes = [0]
        r.capture_serving_growth = lambda **kw: None
        await upgrade._prepare_translation(r, new)
        await upgrade._finalize_translation(r, new)
        assert await upgrade._pause(r, old, new, True)
        await asyncio.wait_for(started.wait(), 1)
        assert not r.xlate_cleanup.done() and not old.dead
        retire = asyncio.create_task(upgrade._retire(r, old))
        await asyncio.sleep(0)
        assert ("old", "veer_detach_kv") not in events
        finish.set()
        await retire
        assert old.dead and not new.dead
        assert events.index(("new", "veer_xlate_finish")) < events.index(("old", "veer_detach_kv"))
        assert events.count(("new", "veer_xlate_release")) == 1
        assert wire == [b'{"t": [13]}\n']
        assert events.count(("new", "veer_xlate_copy")) == bool(live)
        assert events.index(("old", "veer_drop_kv")) < events.index(("new", "veer_xlate_release"))
        assert ("new", "veer_xlate_close") not in events
        rows = [json.loads(s) for s in (tmp_path / "router_phases.jsonl").read_text().splitlines()]
        phases = [p["phase"] for p in rows]
        assert phases.index("xlate_open") < phases.index("xlate_preback") < phases.index("hold")
        assert phases.index("released") < phases.index("xlate_release_dispatched") < phases.index("old_detached")
        for name in ("frozen", "pause_drain", "pause_copy", "pause_inject"):
            row = next(p for p in rows if p["phase"] == name)
            assert row["seconds"] >= 0 and row["in_pause"]
        released = next(p for p in rows if p["phase"] == "released")
        assert 0 <= released["release_s"] <= released["pause_s"]

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["copy", "missing_rank", "check", "inject"])
def test_failure_before_commit_keeps_old_intact(tmp_path, monkeypatch, failure):
    async def run():
        from veer.kvxlate import Wave, WavePlan

        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "engine_args": {}})
        r.translating = True
        r.xlate_prebacked = True
        r.xlate_remap = None
        r.xlate_budget = 4096
        r.xlate_plan = WavePlan([Wave((0,), (), ())], 2048)
        r.xlate_deferred_chunks = ((0, 0),)
        old, new = Engine("old", events), Engine("new", events)
        r.engine = old

        async def freeze(r):
            r.hold()
            return [{"id": "gone#0", "prompt": [11], "output": [], "computed": 4, "blocks": [0], "more": []}]

        async def call(kind, method, *args):
            events.append(("new", method))
            if method == "veer_xlate_check_source" and failure == "check":
                raise RuntimeError("scales changed")
            if method == "veer_xlate_copy":
                if failure == "copy":
                    raise RuntimeError("copy failed")
                if failure == "missing_rank":
                    return []
                return [{"ok": True, "bytes": 256}]
            if method == "veer_inject":
                return {"records": 0}
            return [True] if kind == "rpc" else True

        new.call = call
        if failure == "inject":
            r.config["fail_in_pause"] = "inject"
        monkeypatch.setattr(upgrade, "_freeze", freeze)
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        monkeypatch.setattr(upgrade, "_discard_translation", lambda r: events.append("discard"))
        assert not await upgrade._pause(r, old, new, True)
        assert r.engine is old and not old.dead and new.dead and r.resumed.is_set()
        assert not r.xlate_dropped and not r.xlate_release_dispatched and r.xlate_cleanup is None
        assert not r.xlate_publish_dispatched
        assert ("old", "veer_restore_kv") not in events and ("old", "veer_unfreeze") in events
        assert ("new", "veer_xlate_release") not in events

    asyncio.run(run())


def test_failed_deferred_release_never_retries_or_rolls_back(tmp_path, monkeypatch):
    async def run():
        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        r.translating = True
        r.xlate_sources = [[(0, 128, 7, 100)]]
        r.xlate_deferred_chunks = ((0, 0),)
        old, new, replay = [Engine(n, events) for n in ("old", "new", "replay")]
        r.engine = new
        r.xlate_targets = [[]]

        async def start(*a):
            return replay

        monkeypatch.setattr(upgrade, "_start_new", start)

        async def call(kind, method, *args):
            events.append(("new", method))
            assert r.xlate_release_dispatched
            raise RuntimeError("release reply lost; keeper may still execute")

        new.call = call
        r.release()
        r.phase("released")
        r.xlate_cleanup = asyncio.create_task(upgrade._release_translation(r, new))
        monkeypatch.setattr(
            upgrade, "_keeper_one", lambda *a, **kw: events.append(("free", kw["id"])) if a[1] == "free" else None
        )
        await upgrade._retire(r, old)
        assert old.dead and r.engine is replay and new.dead
        assert events.count(("new", "veer_xlate_release")) == 1
        assert ("old", "veer_restore_kv") not in events and ("old", "veer_unfreeze") not in events
        assert ("free", 7) in events and "xlate_cleanup_failed" in (tmp_path / "router_phases.jsonl").read_text()

    asyncio.run(run())


@interpreted
def test_worker_preback_zeroes_target_and_preserves_source(keeper, worker_module, monkeypatch):
    import os
    from veer import client
    from veer.kvxlate.reference import logical

    src, sb, *_ = pool("P")
    dst, db, *_ = pool("BLNHC")
    for t in sb:
        t.uniform_(-1, 1)
    db[0].fill_(77)
    source_before = [t.clone() for t in sb]
    target_size = sum(dst.allocation_bytes)
    bid = keeper.alloc("kv", target_size, 128, backed=False)["id"]
    mapped = []
    monkeypatch.setattr(client.vmm, "export_fd", lambda h: os.open("/dev/null", os.O_RDONLY))
    monkeypatch.setattr(client.vmm, "import_fd", lambda fd: fd)
    monkeypatch.setattr(client.vmm, "map", lambda *args: mapped.append(args))
    monkeypatch.setattr(client.vmm, "unmap", lambda *a: None)
    monkeypatch.setattr(client.vmm, "free_address", lambda *a: None)
    k = SimpleNamespace(
        call=lambda op, **kw: getattr(keeper, op)(**kw),
        export=keeper.export,
        batch=lambda op, chunks: getattr(keeper, op)(chunks),
    )
    va = db[0].data_ptr()
    m = Mapping(va, target_size, 0)
    m.map_scratch(128)
    p = object.__new__(KeeperPool)
    p.keeper = k
    p.chunk = 128
    p.records = [(0, target_size, bid, va)]
    p.ids = {va: bid}
    p.mappings = {va: m}
    monkeypatch.setattr(client, "tensor_at", lambda ptr, n: db[0].view(torch.uint8).flatten()[ptr - va : ptr - va + n])
    w = worker_module.VeerWorker()
    w.keeper = k
    w.pools = {"kv_cache": p}
    w.xlate_new = p.records
    w.xlate_src, w.xlate_dst = src, dst
    w.xlate_ds = [128]
    w.xlate_sb = torch.tensor([t.data_ptr() for t in sb])
    w.xlate_db = torch.tensor([va])
    w.xlate_maps = []
    w.veer_xlate_prepare([list(range(8))], True)
    assert w.veer_xlate_preback([(0, c) for c in range(target_size // 128)])["ok"]
    assert not db[0].count_nonzero() and all(torch.equal(a, b) for a, b in zip(sb, source_before))
    assert len(m.keeper_chunks) == target_size // 128
    sb[0].fill_(3)
    w.veer_xlate_copy(0, [1, 3, 5], [])
    assert torch.equal(logical(src, sb, [1, 3, 5]), logical(dst, db, [1, 3, 5]))
    assert not logical(dst, db, [0, 2, 4, 6, 7]).count_nonzero()
    target_before = db[0].clone()
    assert w.veer_xlate_finish() and torch.equal(target_before, db[0])
    readonly = Mapping(1234, 128, 0, read_only=True)
    readonly._map(0, 128, 999, owned=False)
    assert mapped[-1][-1] is True


def test_e1_measured_budget_removes_both_boundary_waves(tmp_path, monkeypatch):
    async def run():
        src, dst = pool_layouts("e1", 8000, 2 << 20)
        budget = 9703391232
        data = dict(
            source=src.to_dict(),
            target=dst.to_dict(),
            source_chunks=[2 << 20],
            target_chunks=[2 << 20],
            free_bytes=budget + (256 << 20),
        )
        r = Router({"log_dir": str(tmp_path), "gpus": ["a", "b", "c", "d"]})
        backs = []

        async def call(kind, method, *args):
            if method == "veer_xlate_open":
                return [{"ok": True, **data}] * 4
            if method in ("veer_xlate_prepare", "veer_xlate_memory"):
                return [{"ok": True, "free_bytes": data["free_bytes"]}] * 4
            if method == "veer_xlate_preback":
                backs.extend(args[0])
            return [True] * 4

        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        r.serving_growth_bytes = [1024 << 20] * 4
        r.capture_serving_growth = lambda **kw: None
        new = SimpleNamespace(call=call)
        await upgrade._prepare_translation(r, new)
        await upgrade._finalize_translation(r, new)
        assert r.xlate_prebacked and len(backs) == 1500 and sum(dst.allocation_bytes) == 3145728000
        waves = upgrade._slice_plan(r, list(range(261)))
        assert len(waves) == 1 and len(waves[0][1].block_ids) == 261
        assert not waves[0][1].target_chunks and not waves[0][1].source_chunks
        assert upgrade._slice_plan(r, []) == [] and len(r.xlate_deferred_chunks) == 1500

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["rank_error", "missing_rank"])
def test_partial_preback_failure_discards_target_before_freeze(tmp_path, monkeypatch, failure):
    async def run():
        src, *_ = pool("P")
        dst, *_ = pool("BLNHC")
        events = []
        r = Router({"log_dir": str(tmp_path), "gpus": ["a", "b"], "engine_args": {}})
        r.compat = {"weights": [], "kv": [], "kv_translate": ["axes"]}
        old, new = Engine("old", events), Engine("new", events)
        r.engine = old

        async def attach(*a, **kw):
            return new, None

        async def warm(*a):
            pass

        async def cold(*a):
            events.append("cold")

        async def call(kind, method, *args):
            events.append(("new", method))
            if method == "veer_xlate_open":
                return [{"ok": True, **opened(src, dst)}] * 2
            if method in ("veer_xlate_prepare", "veer_xlate_memory"):
                return [{"ok": True, "free_bytes": opened(src, dst)["free_bytes"]}] * 2
            if method == "veer_xlate_preback":
                events.append("rank a backed")
                return [True, {"ok": False, "reason": "OOM rank b"}] if failure == "rank_error" else [True]
            return True

        def keeper_one(gpu, op, **kw):
            if op == "get":
                return {"value": [(0, 2048, 91, 100)]}
            if op == "free":
                events.append(("discard", gpu, kw["id"]))
            return {}

        new.call = call
        monkeypatch.setattr(upgrade, "_attach", attach)
        monkeypatch.setattr(upgrade, "_warm", warm)
        monkeypatch.setattr(upgrade, "cold", cold)
        monkeypatch.setattr(upgrade, "_keeper_one", keeper_one)
        r.serving_growth_bytes = [0, 0]
        r.capture_serving_growth = lambda **kw: None
        await upgrade.shadow(r)
        assert not r.upgrading and not old.dead and new.dead and not r.xlate_prebacked
        assert events.index(("new", "kill")) < events.index(("discard", "a", 91)) < events.index("cold")
        assert ("discard", "b", 91) in events and ("old", "veer_freeze") not in events
        assert "preparation failed" in (tmp_path / "router_phases.jsonl").read_text()

    asyncio.run(run())


def test_partial_publication_replays_even_without_source_release(tmp_path, monkeypatch):
    async def run():
        from veer.kvxlate import WavePlan
        from veer.router import Req

        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "engine_args": {}})
        r.translating = True
        r.xlate_prebacked = True
        r.xlate_remap = None
        r.xlate_budget = 4096
        r.xlate_plan = WavePlan([], 2048)
        source = [(0, 2048, 7, 100)]
        target = [(0, 2048, 9, 400)]
        r.xlate_targets = [target]
        meta = {"pool/kv_cache": source, "pool/kv_cache_new": target}
        old, new, replay = [Engine(n, events) for n in ("old", "new", "replay")]
        r.engine = old
        q = Req("retained", [11], 8, 0, None, False, None)
        q.out = [12]
        r.reqs[q.id] = q

        async def freeze(r):
            r.hold()
            return []

        async def call(kind, method, *args):
            events.append(("new", method))
            if method == "veer_xlate_publish":
                assert r.xlate_publish_dispatched and not r.xlate_release_dispatched
                meta["pool/kv_cache"] = target
                raise RuntimeError("partial publication; keeper handler may still be queued")
            return [True] if kind == "rpc" else True

        async def start(r, role):
            assert role == "attach-weights" and old.dead and new.dead
            assert r.reqs[q.id] is q and q.prompt + q.out == [11, 12]
            return replay

        def keeper_one(gpu, op, **kw):
            if op == "get":
                return {"value": meta[kw["key"]]}
            if op == "put":
                meta[kw["key"]] = kw["value"]
            if op == "free":
                events.append(("free", kw["id"]))
            return {}

        new.call = call
        monkeypatch.setattr(upgrade, "_freeze", freeze)
        monkeypatch.setattr(upgrade, "_start_new", start)
        monkeypatch.setattr(upgrade, "_keeper_one", keeper_one)
        assert await upgrade._pause(r, old, new, False)
        assert r.engine is replay and r.xlate_cleanup is None and not r.xlate_release_dispatched
        assert ("old", "veer_unfreeze") not in events and ("old", "veer_restore_kv") not in events
        assert events.count(("free", 7)) == events.count(("free", 9)) == 1
        assert ("new", "veer_xlate_release") not in events

    asyncio.run(run())


@pytest.mark.parametrize("abort_first", [False, True])
def test_queued_publication_cannot_overwrite_replay_metadata(keeper, monkeypatch, abort_first):
    import socket
    import threading
    from veer.keeper import send_msg, recv_msg

    bid = keeper.alloc("kv", 256, 128)["id"]
    records = [[0, 256, bid, 100]]
    pending, proceed = threading.Event(), threading.Event()
    lock = threading.Lock()

    class DelayedLock:
        def __enter__(self):
            pending.set()
            assert proceed.wait(2)
            lock.acquire()

        def __exit__(self, *args):
            lock.release()

    keeper.lock = DelayedLock()
    conn, server = socket.socketpair()
    conn.settimeout(2)
    sendall = socket.socket.sendall
    monkeypatch.setattr(socket.socket, "sendall", lambda sock, data: sendall(sock, data) if data else None)
    thread = threading.Thread(target=keeper.serve, args=(server,), daemon=True)
    thread.start()
    try:
        send_msg(conn, {"op": "publish_translation", "records": records, "descriptor": {"generation": "old target"}})
        assert pending.wait(2)
        if abort_first:
            keeper.free(bid)
            keeper.put("pool/kv_cache", ["replay"])
            keeper.put("kv_descriptor", {"generation": "replay"})
            keeper.put("pool/kv_cache_new", ["next preparation"])
        proceed.set()
        reply, _ = recv_msg(conn)
        if abort_first:
            assert "error" in reply
            assert keeper.meta == {
                "pool/kv_cache": ["replay"],
                "kv_descriptor": {"generation": "replay"},
                "pool/kv_cache_new": ["next preparation"],
            }
        else:
            assert reply["ok"]
            assert keeper.meta == {
                "pool/kv_cache": records,
                "kv_descriptor": {"generation": "old target"},
                "pool/kv_cache_new": [],
            }
    finally:
        proceed.set()
        conn.close()
        thread.join(2)
        assert not thread.is_alive()


def test_default_reserve_is_64_mib_and_zero_growth_never_refused(monkeypatch):
    monkeypatch.delenv("VEER_XLATE_RESERVE_MIB", raising=False)
    src, dst = pool_layouts("e1", 2048, 2 << 20)
    opened = [
        dict(
            source=src.to_dict(),
            target=dst.to_dict(),
            source_chunks=[2 << 20] * len(src.allocation_bytes),
            target_chunks=[2 << 20],
            free_bytes=187 << 20,
        )
    ]
    plan, budget = upgrade._wave_plan(opened, list(range(64)))
    assert budget == (187 - 64) << 20 and plan.peak_extra_bytes <= budget


@pytest.mark.parametrize("shrink_mib", [0, 2, 16])
def test_current_budget_replans_before_freeze(tmp_path, monkeypatch, shrink_mib):
    async def run():
        monkeypatch.delenv("VEER_XLATE_RESERVE_MIB", raising=False)
        src, dst = pool_layouts("e1", 33234, 2 << 20)
        initial = (389 + 64) << 20
        current = initial - (shrink_mib << 20)
        data = dict(
            source=src.to_dict(),
            target=dst.to_dict(),
            source_chunks=[2 << 20],
            target_chunks=[2 << 20],
            free_bytes=initial,
        )
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        calls = []

        async def call(kind, method, *args):
            calls.append((method, args))
            assert not r.upgrading
            if method == "veer_xlate_open":
                return [{"ok": True, **data}]
            return [{"ok": True, "free_bytes": current}]

        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        new = SimpleNamespace(call=call)
        await upgrade._prepare_translation(r, new)
        if hasattr(upgrade, "_finalize_translation"):
            await upgrade._finalize_translation(r, new)
        assert not r.xlate_prebacked
        assert r.xlate_budget == current - (64 << 20)
        assert r.xlate_plan.peak_extra_bytes <= r.xlate_budget
        prepared = [args[0] for method, args in calls if method == "veer_xlate_prepare"]
        assert len(prepared) == (2 if shrink_mib else 1)
        assert prepared[-1] == [list(w.block_ids) for w in r.xlate_plan.waves]

    asyncio.run(run())


def test_preback_waits_for_switch_and_measured_growth(tmp_path, monkeypatch):
    async def run():
        src, *_ = pool("P")
        dst, *_ = pool("BLNHC")
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        r.serving_growth_bytes = [8192]
        r.capture_serving_growth = lambda **kw: None
        calls = []

        async def call(kind, method, *args):
            calls.append(method)
            if method == "veer_xlate_open":
                return [{"ok": True, **opened(src, dst)}]
            return [{"ok": True, "free_bytes": opened(src, dst)["free_bytes"]}]

        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        new = SimpleNamespace(call=call)
        await upgrade._prepare_translation(r, new)
        assert "veer_xlate_preback" not in calls, "preback must wait until await_switch has returned"
        await upgrade._finalize_translation(r, new)
        assert not r.xlate_prebacked and "veer_xlate_preback" not in calls
        assert "serving" in (tmp_path / "router_phases.jsonl").read_text()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["timeout", "rank_error"])
def test_cleanup_failure_replays_retained_requests(tmp_path, monkeypatch, failure):
    async def run():
        from veer.router import Req

        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "pause_timeout_s": 0.01})
        r.translating = True
        r.xlate_sources = [[(0, 128, 7, 100)]]
        r.xlate_targets = [[(0, 128, 9, 400)]]
        r.xlate_deferred_chunks = ((0, 0),)
        old, new, replay = [Engine(n, events) for n in ("old", "new", "replay")]
        r.engine = new
        q = Req("retained", [11], 8, 0, None, False, None)
        q.out = [12, 13]
        r.reqs[q.id] = q

        async def call(kind, method, *args):
            events.append(("new", method))
            if failure == "timeout":
                await asyncio.Event().wait()
            return [{"ok": False, "error": "rank 0 application error"}]

        async def start(router, role):
            assert old.dead and new.dead and not r.resumed.is_set() and not r.admit.is_set()
            assert role == "attach-weights" and q.body()["prompt_token_ids"] == [11, 12, 13]
            return replay

        new.call = call
        monkeypatch.setattr(upgrade, "_start_new", start)
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: events.append(("keeper", a[1], kw.get("id"))))
        r.release()
        r.xlate_cleanup = asyncio.create_task(upgrade._release_translation(r, new))
        await upgrade._retire(r, old)
        assert r.engine is replay and r.resumed.is_set() and r.admit.is_set()
        assert old.dead and new.dead
        assert ("old", "veer_unfreeze") not in events and ("old", "veer_restore_kv") not in events
        assert events.count(("new", "veer_xlate_release")) == 1

    asyncio.run(run())


def test_detach_death_still_kills_group_and_frees_source(tmp_path, monkeypatch):
    async def run():
        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        r.translating = True
        r.xlate_sources = [[(0, 128, 7, 100)]]
        old, new = Engine("old", events), Engine("new", events)
        r.engine = new

        async def detach(*args):
            events.append("detach died")
            raise ConnectionError("old worker died during cleanup")

        old.call = detach
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: events.append(("free", kw["id"])))
        await upgrade._retire(r, old)
        assert old.dead and not new.dead and ("free", 7) in events
        assert events.index(("old", "kill")) < events.index(("free", 7))

    asyncio.run(run())


def test_open_rejects_legacy_keeper_before_imports(worker_module):
    w = worker_module.VeerWorker()
    w.role = "attach-translate"
    w.kv_compatible = True
    calls = []

    def call(op, **kw):
        calls.append(op)
        if op == "version":
            raise RuntimeError("unknown op 'version'")
        raise AssertionError("legacy keeper was used before its version was checked")

    w.keeper = SimpleNamespace(call=call)
    with pytest.raises(RuntimeError, match="both engines and the keeper.*this Veer version"):
        w.veer_xlate_open()
    assert calls == ["version"]


def test_application_error_drains_all_ranks():
    import ast
    from pathlib import Path
    from collections import deque
    from concurrent.futures import Future, InvalidStateError
    from contextlib import suppress
    import time, pickle
    import cloudpickle

    try:
        from veer import rpc
    except ImportError:

        def legacy(core, method, args, timeout):
            return core.model_executor.collective_rpc(lambda w: getattr(w, method)(*args), timeout=timeout)

        rpc = SimpleNamespace(collective=legacy)
    path = Path(__import__("vllm").__file__).parent / "v1/executor/multiproc_executor.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MultiprocExecutor")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "collective_rpc")
    future = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FutureWrapper")
    ns = dict(
        Future=Future,
        InvalidStateError=InvalidStateError,
        suppress=suppress,
        time=time,
        pickle=pickle,
        cloudpickle=cloudpickle,
        WorkerProc=SimpleNamespace(ResponseStatus=SimpleNamespace(SUCCESS=0)),
    )
    exec("from __future__ import annotations\n" + ast.unparse(future) + "\n" + ast.unparse(method), ns)
    queues = [deque(), deque()]

    def broken():
        raise ValueError("recoverable application error")

    workers = [SimpleNamespace(cleanup=broken), SimpleNamespace(cleanup=lambda: {"ok": True, "free_bytes": 999})]

    def enqueue(msg):
        method, args, kwargs, _ = msg
        fn = cloudpickle.loads(method)
        for q, w in zip(queues, workers):
            try:
                q.append((0, fn(w, *args, **kwargs)))
            except Exception as e:
                q.append((1, str(e)))

    ex = SimpleNamespace(
        is_failed=False,
        rpc_broadcast_mq=SimpleNamespace(enqueue=enqueue),
        response_mqs=[SimpleNamespace(dequeue=lambda timeout, q=q: q.popleft()) for q in queues],
        futures_queue=deque(),
    )
    ex.collective_rpc = lambda *a, **kw: ns["collective_rpc"](ex, *a, **kw)
    with pytest.raises(RuntimeError, match="recoverable application error"):
        rpc.collective(SimpleNamespace(model_executor=ex), "cleanup", [], 1)
    assert not any(queues), "a cleanup reply would be consumed as the next model output"


def test_uncertain_collective_stops_core():
    from veer import rpc

    def timeout(*a, **kw):
        raise TimeoutError("missing rank")

    with pytest.raises(SystemExit, match="uncertain collective"):
        rpc.collective(SimpleNamespace(model_executor=SimpleNamespace(collective_rpc=timeout)), "cleanup", [], 0.1)


def test_recovery_hold_fences_previous_release_timer(tmp_path):
    async def run():
        r = Router({"log_dir": str(tmp_path)})
        r.hold()
        r.release(["first"], 0.01)
        r.hold()
        await asyncio.sleep(0.03)
        assert not r.admit.is_set() and not r.resumed.is_set()
        r.release()
        assert r.admit.is_set() and r.resumed.is_set() and r.wave_done.is_set()

    asyncio.run(run())


def test_nvml_serving_bound_uses_last_minute_peak(tmp_path, monkeypatch):
    r = Router({"log_dir": str(tmp_path), "gpus": ["a", "b"]})
    monkeypatch.setattr(upgrade.time, "time", lambda: 100)
    r.serving_memory.extend([(39, [99999, 99999]), (40, [200, 900]), (70, [1000, 300]), (99, [100, 100])])
    r.capture_serving_growth()
    assert r.serving_growth_bytes == [1000, 900]
    r.serving_memory.clear()
    r.capture_serving_growth()
    assert r.serving_growth_bytes is None


def test_shadow_preback_follows_manual_switch(tmp_path, monkeypatch):
    async def run():
        src, *_ = pool("P")
        dst, *_ = pool("BLNHC")
        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "engine_args": {}})
        r.compat = {"weights": [], "kv": [], "kv_translate": ["axes"]}
        r.engine = Engine("old", events)
        new = Engine("new", events)
        r.serving_growth_bytes = [512]
        r.manual_switch = True
        r.capture_serving_growth = lambda **kw: None
        prepared = asyncio.Event()

        async def attach(*a):
            return new, None

        async def warm(*a):
            pass

        async def call(kind, method, *args):
            events.append(method)
            if method == "veer_xlate_open":
                return [{"ok": True, **opened(src, dst)}]
            if method == "veer_xlate_prepare":
                prepared.set()
            return [{"ok": True, "free_bytes": opened(src, dst)["free_bytes"]}]

        async def pause(*args):
            assert r.switch.is_set() and events[-1] == "veer_xlate_preback"
            events.append("freeze")
            return False

        new.call = call
        monkeypatch.setattr(upgrade, "_attach", attach)
        monkeypatch.setattr(upgrade, "_warm", warm)
        monkeypatch.setattr(upgrade, "_pause", pause)
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        task = asyncio.create_task(upgrade.shadow(r))
        await prepared.wait()
        await asyncio.sleep(0)
        assert "veer_xlate_preback" not in events
        r.switch.set()
        await task
        assert events[-2:] == ["veer_xlate_preback", "freeze"]

    asyncio.run(run())


@pytest.mark.parametrize("stream_dies", [False, True])
def test_cleanup_replay_delivers_continuation_once(tmp_path, monkeypatch, stream_dies):
    import json
    import veer.router as module

    async def run():
        wire = []
        events = []

        class Resp:
            async def prepare(self, r):
                pass

            async def write(self, data):
                wire.append(json.loads(data))

        monkeypatch.setattr(module.web, "StreamResponse", Resp)
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "pause_timeout_s": 0.01})
        old, new, replay = [Engine(n, events) for n in ("old", "new", "replay")]
        r.engine = new
        r.translating = True
        r.xlate_sources = [[]]
        r.xlate_targets = [[]]
        r.xlate_deferred_chunks = ()
        started = asyncio.Event()
        crash = asyncio.Event()
        bodies = []

        async def stream(engine, q):
            bodies.append(q.body())
            if engine is new:
                await q.emit([12])
                started.set()
                await crash.wait()
                raise ConnectionError("core terminated on uncertain collective before watchdog fired")
            assert engine is replay and bodies[-1]["prompt_token_ids"] == [11, 12]
            q.done = True
            await q.emit([13])

        r._stream = stream

        async def body():
            return {"request_id": "a", "prompt_token_ids": [11], "max_tokens": 8}

        async def start(*args):
            assert old.dead and new.dead
            await asyncio.sleep(0)
            return replay

        async def timeout(*args):
            await asyncio.Event().wait()

        new.call = timeout
        monkeypatch.setattr(upgrade, "_start_new", start)
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: None)
        r.release()
        task = asyncio.create_task(r.generate(SimpleNamespace(json=body)))
        await started.wait()
        r.xlate_cleanup = asyncio.create_task(upgrade._release_translation(r, new))
        if stream_dies:
            crash.set()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert "a" in r.reqs and not task.done(), "core death must retain requests until cleanup recovery"
        await upgrade._retire(r, old)
        await asyncio.wait_for(task, 0.2)
        assert wire == [{"t": [12]}, {"t": [13]}, {"done": True}] and len(bodies) == 2

    asyncio.run(run())


class Response:
    def __init__(self, status=200, result=True, body="", content=None):
        self.status, self.result, self.body, self.content = status, result, body, content

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def text(self):
        return self.body

    async def json(self):
        return {"result": self.result}


@pytest.mark.parametrize(
    "failure,healthy,cleanup_pending",
    [
        ("unpin_dead", True, True),
        ("ack_dead", True, True),
        ("unpin_timeout", False, True),
        ("unpin_application", True, True),
        ("stream", True, True),
        ("stream", False, True),
        ("slow_health", False, True),
        ("unpin_dead", True, False),
        ("ack_dead", True, False),
    ],
)
def test_control_and_stream_recovery(tmp_path, monkeypatch, keeper, failure, healthy, cleanup_pending):
    import veer.router as module

    async def run():
        wire, events, bodies = [], [], []

        class ClientResponse:
            async def prepare(self, request):
                pass

            async def write(self, data):
                wire.append(json.loads(data))

        monkeypatch.setattr(module.web, "StreamResponse", ClientResponse)
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "pause_timeout_s": 0.2})
        old = Engine("old", events)
        entered, cleanup_done = asyncio.Event(), asyncio.Event()
        health_started, health_done = asyncio.Event(), asyncio.Event()
        r.translating = True
        source = keeper.alloc("kv_cache", 256, 128)["id"]
        target = keeper.alloc("kv_cache", 256, 128)["id"]
        r.xlate_sources = [[(0, 256, source)]]
        r.xlate_targets = [[(0, 256, target)]]
        counts = {"generate": 0, "control": 0, "health": 0}

        def make_engine(version):
            e = object.__new__(HTTPEngine)
            e.version, e.url, e.rpc_timeout = version, version, 0.2
            e.proc = SimpleNamespace(poll=lambda: None)
            e.dead = False

            async def kill():
                e.dead = True
                events.append((version, "kill"))

            e.kill = kill

            async def lines():
                if version == "initial":
                    entered.set()
                    await asyncio.Event().wait()
                if version == "new" and counts["generate"] == 1:
                    yield json.dumps({"t": [12], "done": failure == "ack_dead"}).encode()
                    if failure in ("stream", "slow_health"):
                        raise aiohttp.ClientPayloadError("one request socket failed")
                    await asyncio.Event().wait()
                else:
                    yield json.dumps({"t": [13], "done": True}).encode()

            def post(url, **kw):
                if url.endswith("/generate"):
                    bodies.append((version, kw["json"]))
                    if version == "new":
                        counts["generate"] += 1
                    return Response(content=lines())
                if version == "new" and (
                    (url.endswith("/veer_unpin") and failure.startswith("unpin"))
                    or (url.endswith("/veer_ack_outputs") and failure == "ack_dead")
                ):
                    counts["control"] += 1
                    if counts["control"] == 1:
                        if failure == "unpin_timeout":
                            raise TimeoutError("control timed out")
                        return Response(
                            500, body="EngineDeadError" if failure.endswith("dead") else "ValueError: bad pin"
                        )
                return Response()

            def get(url, **kw):
                assert url.endswith("/health")
                counts["health"] += 1
                if failure == "slow_health":

                    class SlowHealth(Response):
                        async def __aenter__(self):
                            health_started.set()
                            await health_done.wait()
                            return self

                    return SlowHealth(500)
                return Response(200 if healthy else 500)

            e.session = SimpleNamespace(post=post, get=get)
            return e

        initial, new, replay = map(make_engine, ("initial", "new", "replay"))
        r.engine = initial

        async def body():
            return {"request_id": "a", "prompt_token_ids": [11], "max_tokens": 8}

        async def unpin(q):
            await new.call("utility", "veer_unpin", ["a#0"])

        async def start(*args):
            assert "a" in r.reqs, "failed control RPC deleted the request before recovery"
            assert r.reqs["a"].out == [12]
            assert old.dead and new.dead
            return replay

        monkeypatch.setattr(upgrade, "_start_new", start)
        monkeypatch.setattr(upgrade, "_keeper_one", lambda gpu, op, **kw: getattr(keeper, op)(**kw))
        r.release()
        task = asyncio.create_task(r.generate(SimpleNamespace(json=body)))
        await entered.wait()
        r.hold()
        r.interrupt()
        r.engine, r.on_first_token = new, unpin
        r.retiring_old = old
        r.xlate_cleanup = asyncio.create_task(cleanup_done.wait()) if cleanup_pending else None
        r.release()
        for _ in range(30):
            await asyncio.sleep(0)
        unhealthy = not healthy or failure.endswith("dead")
        if unhealthy and cleanup_pending:
            assert "a" in r.reqs and not task.done(), "retain even terminal requests until recovery"
        cleanup_done.set()
        retire = asyncio.create_task(upgrade._retire(r, old))
        if failure == "slow_health":
            await asyncio.wait_for(health_started.wait(), 1)
            for _ in range(5):
                await asyncio.sleep(0)
            assert not retire.done(), "retirement must join the in-flight health verdict"
            health_done.set()
        await retire
        if failure == "stream" and healthy:
            with pytest.raises(aiohttp.ClientPayloadError):
                await task
        else:
            await asyncio.wait_for(task, 1)
            assert wire == (
                [{"t": [12]}, {"done": True}] if failure == "ack_dead" else [{"t": [12]}, {"t": [13]}, {"done": True}]
            )
        assert new.dead is unhealthy
        assert source not in keeper.allocs
        assert (target in keeper.allocs) is (not unhealthy)
        assert r.engine is (replay if unhealthy else new)
        if failure == "stream" or failure == "unpin_application":
            assert counts["health"] == 1
        if unhealthy and failure != "ack_dead":
            assert bodies[-1][1]["prompt_token_ids"] == [11, 12]
        assert not r.reqs

    asyncio.run(run())


def test_refresh_growth_and_free_at_preback(tmp_path, monkeypatch):
    async def run():
        monkeypatch.delenv("VEER_XLATE_RESERVE_MIB", raising=False)
        src, dst = pool_layouts("e1", 1024, 2 << 20)
        assert sum(dst.allocation_bytes) == 384 << 20
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        r.engine = SimpleNamespace(proc=SimpleNamespace(pid=10))
        r.serving_growth_bytes = [512 << 20]
        r.serving_memory.append((time.time(), [512 << 20]))
        samples, calls = [], []
        nv = SimpleNamespace(
            nvmlInit=lambda: None,
            nvmlMemory_v2=2,
            nvmlDeviceGetHandleByUUID=lambda gpu: gpu,
            nvmlDeviceGetMemoryInfo=lambda *a: samples.append("sample") or SimpleNamespace(used=1792 << 20),
            nvmlDeviceGetComputeRunningProcesses=lambda h: [SimpleNamespace(pid=10, usedGpuMemory=768 << 20)],
        )
        monkeypatch.setitem(sys.modules, "pynvml", nv)
        monkeypatch.setattr("veer.router.os.getpgid", lambda pid: pid)
        monkeypatch.setattr(
            upgrade,
            "_keeper_one",
            lambda *a, **kw: {"bytes": {"weights": 640 << 20, "kv_cache": 384 << 20}, "value": []},
        )

        async def call(kind, method, *args):
            calls.append(method)
            data = dict(
                source=src.to_dict(),
                target=dst.to_dict(),
                source_chunks=[2 << 20],
                target_chunks=[2 << 20],
                free_bytes=1000 << 20,
            )
            return [{"ok": True, **data}]

        new = SimpleNamespace(call=call)
        await upgrade._prepare_translation(r, new)
        await upgrade._finalize_translation(r, new)
        assert samples and r.serving_growth_bytes == [768 << 20]
        assert calls.count("veer_xlate_memory") >= 1
        assert not r.xlate_prebacked and "veer_xlate_preback" not in calls
        assert "in-pause waves retained" in (tmp_path / "router_phases.jsonl").read_text()

    asyncio.run(run())


@pytest.mark.parametrize("drift", [-2, 2, 100])
def test_prepared_plan_survives_memory_drift(tmp_path, monkeypatch, drift):
    async def run():
        monkeypatch.delenv("VEER_XLATE_RESERVE_MIB", raising=False)
        src, dst = pool_layouts("e1", 1024, 2 << 20)
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        r.capture_serving_growth = lambda **kw: None
        switched, calls = False, []

        async def call(kind, method, *args):
            calls.append((method, switched))
            if method == "veer_xlate_open":
                return [
                    {
                        "ok": True,
                        "source": src.to_dict(),
                        "target": dst.to_dict(),
                        "source_chunks": [2 << 20],
                        "target_chunks": [2 << 20],
                        "free_bytes": 1000 << 20,
                    }
                ]
            return [{"ok": True, "free_bytes": (600 + (drift if switched else 0)) << 20}]

        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        new = SimpleNamespace(call=call)
        await upgrade._prepare_translation(r, new)
        before = r.xlate_plan
        switched = True
        await upgrade._finalize_translation(r, new)
        assert r.xlate_plan is before
        assert calls.count(("veer_xlate_prepare", False)) == 1
        assert ("veer_xlate_prepare", True) not in calls
        assert r.xlate_budget <= (600 << 20) - (64 << 20), "post-prepare free bytes were discarded"
        assert "xlate_replanned" not in (tmp_path / "router_phases.jsonl").read_text()

    asyncio.run(run())


@pytest.mark.parametrize("remaining,expected", [(350, "waves"), (80, "cold")])
def test_drained_preback_oom_replans(tmp_path, monkeypatch, remaining, expected):
    async def run():
        monkeypatch.delenv("VEER_XLATE_RESERVE_MIB", raising=False)
        src, dst = pool_layouts("e1", 1024, 2 << 20)
        r = Router({"log_dir": str(tmp_path), "gpus": ["a", "b"], "engine_args": {}})
        r.compat = {"weights": [], "kv": [], "kv_translate": ["axes"]}
        r.serving_growth_bytes = [0, 0]
        r.capture_serving_growth = lambda **kw: None
        events = []
        old, new = Engine("old", events), Engine("new", events)
        r.engine = old
        freed = False

        async def call(kind, method, *args):
            nonlocal freed
            events.append(method)
            assert not r.upgrading
            if method == "veer_xlate_open":
                return [
                    {
                        "ok": True,
                        "source": src.to_dict(),
                        "target": dst.to_dict(),
                        "source_chunks": [2 << 20],
                        "target_chunks": [2 << 20],
                        "free_bytes": 1000 << 20,
                    }
                ] * 2
            if method == "veer_xlate_preback":
                return [{"ok": True}, {"ok": False, "preback_oom": "CUDA_ERROR_OUT_OF_MEMORY"}]
            if method == "veer_xlate_unback":
                freed = True
            return [{"ok": True, "free_bytes": (remaining if freed else 1000) << 20}] * 2

        new.call = call

        async def attach(*a):
            return new, None

        async def warm(*a):
            pass

        async def cold(*a):
            events.append("cold")

        async def pause(*a):
            assert freed and not new.dead and not r.xlate_prebacked
            assert r.xlate_plan.peak_extra_bytes <= (remaining - 64) << 20
            events.append("pause")
            return False

        monkeypatch.setattr(upgrade, "_attach", attach)
        monkeypatch.setattr(upgrade, "_warm", warm)
        monkeypatch.setattr(upgrade, "_pause", pause)
        monkeypatch.setattr(upgrade, "cold", cold)
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        await upgrade.shadow(r)
        assert freed, "release partial target backing before deciding waves versus cold"
        assert ("pause" in events) is (expected == "waves")
        assert ("cold" in events) is (expected == "cold")
        assert new.dead is (expected == "cold") and not old.dead
        assert events.count("veer_xlate_preback") == 1
        rows = [json.loads(s) for s in (tmp_path / "router_phases.jsonl").read_text().splitlines()]
        assert any(p["phase"] == "xlate_replanned" and p["path"] == expected for p in rows)

    asyncio.run(run())


def test_worker_releases_partial_preback(keeper, worker_module, monkeypatch):
    from veer.client import KeeperPool, Mapping
    from veer import client, rpc

    aid = keeper.alloc("kv_cache", 256, 128)["id"]
    bid = keeper.alloc("kv_cache", 256, 128, backed=False)["id"]
    keeper.recreate_chunks(bid, [0])
    keeper.put("xlate_source_released", False)
    monkeypatch.setattr(client.vmm, "map", lambda *a: None)
    monkeypatch.setattr(client.vmm, "unmap", lambda *a: None)
    k = SimpleNamespace(call=lambda op, **kw: getattr(keeper, op)(**kw))
    m = Mapping(1000, 256, 0)
    m.map_scratch(128)
    m.unmap([0])
    p = object.__new__(KeeperPool)
    p.keeper, p.chunk, p.ids, p.mappings = k, 128, {1000: bid}, {1000: m}
    p.records = [(0, 256, bid, 1000)]
    w = worker_module.VeerWorker()
    w.keeper, w.pools, w.xlate_new = k, {"kv_cache": p}, p.records

    def oom(*a):
        raise torch.OutOfMemoryError("out of memory")

    w.veer_xlate_copy = oom
    reply = rpc.worker_call(w, "veer_xlate_preback", [[]])
    assert reply.get("value", {}).get("preback_oom"), "OOM must be data until every rank has drained"
    assert w.veer_xlate_unback()["ok"]
    assert keeper.info(bid)["live"] == [] and keeper.info(aid)["live"] == [0, 1]
    assert set(m.pieces) == {0, 128} and not m.keeper_chunks
    assert not keeper.get("xlate_source_released")["value"]


@pytest.mark.parametrize("dead", [False, True])
def test_driver_health_checks_core(dead):
    import ast
    from pathlib import Path
    from aiohttp import web

    source = Path(upgrade.__file__).with_name("driver.py")
    health = next(
        n for n in ast.walk(ast.parse(source.read_text())) if isinstance(n, ast.AsyncFunctionDef) and n.name == "health"
    )
    calls = []

    async def check_health():
        calls.append("core")
        if dead:
            raise RuntimeError("EngineDeadError")

    ns = dict(
        web=web,
        engine=SimpleNamespace(check_health=check_health),
        vllm=SimpleNamespace(__version__="test"),
        os=SimpleNamespace(getpid=lambda: 1),
    )
    exec(compile(ast.Module(body=[health], type_ignores=[]), str(source), "exec"), ns)
    if dead:
        with pytest.raises(RuntimeError, match="EngineDeadError"):
            asyncio.run(ns["health"](None))
    else:
        assert asyncio.run(ns["health"](None)).status == 200
    assert calls == ["core"]


def test_growth_refresh_failure_invalidates_old_bound(tmp_path, monkeypatch):
    r = Router({"log_dir": str(tmp_path), "gpu": "a"})
    r.serving_memory.append((time.time(), [100]))
    cancelled = []
    r.memory_sampler = SimpleNamespace(cancel=lambda: cancelled.append(True))
    monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"bytes": {"weights": 600, "kv_cache": 300}})
    r.capture_serving_growth()
    assert r.serving_growth_bytes == [100] and not cancelled

    def unavailable():
        raise RuntimeError("NVML unavailable at switch")

    monkeypatch.setitem(sys.modules, "pynvml", SimpleNamespace(nvmlInit=unavailable))
    r.capture_serving_growth(refresh=True)
    assert r.serving_growth_bytes is None and not cancelled
    assert "NVML unavailable at switch" in (tmp_path / "router_phases.jsonl").read_text()


def local_client(keeper):
    return SimpleNamespace(
        call=lambda op, **kw: getattr(keeper, op)(**kw),
        export=keeper.export,
        batch=lambda op, chunks: getattr(keeper, op)(chunks),
    )


@pytest.mark.parametrize("count", [253, 254, 6192])
def test_batch_socketpair_many_descriptors_and_commit(keeper, monkeypatch, count):
    sent, exported = [], []
    original = socket.send_fds

    def send(sock, buffers, fds, *args, **kw):
        sent.append(len(fds))
        return original(sock, buffers, fds, *args, **kw)

    def export(handle):
        fd = os.open("/dev/null", os.O_RDONLY)
        exported.append(fd)
        return fd

    monkeypatch.setattr(socket, "send_fds", send)
    monkeypatch.setattr(vmm, "export_fd", export)
    conn, server = socket.socketpair()
    conn.settimeout(10)
    thread = threading.Thread(target=keeper.serve, args=(server,), daemon=True)
    thread.start()
    k = object.__new__(client.Keeper)
    k.sock = conn
    try:
        source = k.call("alloc", tag="kv", size=count * 128, chunk=128)["id"]
        target = k.call("alloc", tag="kv", size=count * 128, chunk=128, backed=False)["id"]
        token = k.call(
            "prepare_move", pairs=[((source, i), (target, i)) for i in range(count)], progress_key="released"
        )["token"]
        sent.clear()
        info, fds = k.batch("export_batch", [(source, i) for i in range(count)])
        try:
            assert len(fds) == count == len(info["runs"])
            assert all(os.fstat(fd).st_mode for fd in fds)
            assert sent[0] == 0
            assert sent[1:] == [MAX_FDS] * (count // MAX_FDS) + ([count % MAX_FDS] if count % MAX_FDS else [])
        finally:
            for fd in fds:
                os.close(fd)
        assert k.call("info", id=target)["live"] == []
        k.call("put", key="scales", value=[2])
        k.call("commit_move", token=token)
        k.call("commit_move", token=token)
        assert k.call("get", key="released")["value"]
        assert k.call("info", id=source)["live"] == []
        assert len(k.call("info", id=target)["live"]) == count
        k.call("release_batch", chunks=[(target, i) for i in range(count)])
        assert len(keeper.freed) == count
        info, fds = k.batch("recreate_batch", [(target, i) for i in range(count)])
        assert len(fds) == 1 and info["runs"][0]["count"] == count
        for fd in fds:
            os.close(fd)
        k.call("free", id=target)
        assert len(keeper.freed) == count + 1
    finally:
        conn.close()
        thread.join(10)
    assert not thread.is_alive()
    for fd in exported:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_prepared_move_validation_and_stale_abort(keeper):
    a = keeper.alloc("kv", 512, 128)["id"]
    b = keeper.alloc("kv", 512, 128, backed=False)["id"]
    before = keeper.allocs
    with pytest.raises(AssertionError, match="duplicate"):
        keeper.prepare_move([((a, 0), (b, 0)), ((a, 1), (b, 0))], "released")
    assert keeper.allocs is before and keeper.info(a)["live"] == list(range(4))
    token = keeper.prepare_move([((a, i), (b, i)) for i in range(4)], "released")["token"]
    assert keeper.allocs is before and keeper.info(b)["live"] == []
    keeper.free(b)
    with pytest.raises(KeyError):
        keeper.commit_move(token)
    assert keeper.info(a)["live"] == list(range(4)) and not keeper.freed


def test_extent_cannot_be_partially_exported_released_or_moved(keeper, monkeypatch):
    monkeypatch.setattr(vmm, "export_fd", lambda _: os.open("/dev/null", os.O_RDONLY))
    a = keeper.alloc("kv", 512, 128, backed=False)["id"]
    b = keeper.alloc("kv", 512, 128, backed=False)["id"]
    _, fds = keeper.recreate_batch([(a, i) for i in range(4)])
    for fd in fds:
        os.close(fd)
    for action in (
        lambda: keeper.export(a, [1]),
        lambda: keeper.release_batch([(a, 1)]),
        lambda: keeper.prepare_move([((a, 1), (b, 1))], "released"),
    ):
        with pytest.raises(AssertionError, match="partial physical extent"):
            action()
    assert keeper.info(a)["live"] == list(range(4)) and not keeper.freed
    keeper.commit_move(keeper.prepare_move([((a, i), (b, i)) for i in range(4)], "released")["token"])
    assert keeper.info(b)["extents"] == [(0, 4)] and keeper.info(a)["extents"] == []
    keeper.free(a)
    keeper.free(b)
    assert len(keeper.freed) == 1


def test_export_failure_closes_partial_descriptors(keeper, monkeypatch):
    a = keeper.alloc("kv", 512, 128)["id"]
    fds = []

    def export(_):
        if len(fds) == 2:
            raise RuntimeError("export failed")
        fd = os.open("/dev/null", os.O_RDONLY)
        fds.append(fd)
        return fd

    monkeypatch.setattr(vmm, "export_fd", export)
    with pytest.raises(RuntimeError):
        keeper.export_batch([(a, i) for i in range(4)])
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def fake_vmm(monkeypatch):
    events = []
    monkeypatch.setattr(vmm, "export_fd", lambda _: os.open("/dev/null", os.O_RDONLY))
    monkeypatch.setattr(vmm, "import_fd", lambda fd: events.append(("import", fd)) or fd)
    monkeypatch.setattr(vmm, "map", lambda *args: events.append(("map", *args)))
    monkeypatch.setattr(vmm, "set_access", lambda *args: events.append(("access", *args)))
    monkeypatch.setattr(vmm, "unmap", lambda *args: events.append(("unmap", *args)))
    monkeypatch.setattr(vmm, "free_address", lambda *args: events.append(("free_va", *args)))
    return events


def test_batch_restoration_one_map_per_run(keeper, monkeypatch):
    events = fake_vmm(monkeypatch)
    a = keeper.alloc("kv", 1024, 128, backed=False)["id"]
    m = Mapping(4096, 1024, 0)
    m.map_scratch(128)
    p = object.__new__(KeeperPool)
    p.keeper = local_client(keeper)
    p.chunk = 128
    p.ids = {4096: a}
    p.mappings = {4096: m}
    events.clear()
    out = p.restore_batch([(a, c) for c in [0, 1, 2, 5, 6]])
    assert out["map_calls"] == 2
    assert [x[2] for x in events if x[0] == "map"] == [384, 256]
    with pytest.raises(AssertionError, match="partial mapped extent"):
        m.unmap([128])
    m.unmap([0, 128, 256])
    assert set(m.keeper_chunks) == {640, 768}


def test_range_unmap_never_crosses_holes_and_source_drop_is_reversible(keeper, worker_module, monkeypatch):
    events = fake_vmm(monkeypatch)
    a = keeper.alloc("kv", 512, 128)["id"]
    k = local_client(keeper)
    m = Mapping(4096, 512, 0)
    m.map_keeper(k, a)
    events.clear()
    m.unmap([0, 128, 384])
    assert [e[1:] for e in events if e[0] == "unmap"] == [(4096, 256), (4480, 128)]
    m.map_keeper(k, a, [0, 1, 3], replace=True)
    p = SimpleNamespace(records=[(0, 512, a, 4096)], ids={4096: a}, mappings={4096: m})
    w = worker_module.VeerWorker()
    w.pools = {"kv_cache": p}
    w.keeper = k
    w.kv_desc = {"layers": [{"alloc": 0}]}
    w.model_runner = SimpleNamespace(get_model=lambda: None, kv_caches=[])
    monkeypatch.setattr(worker_module.vllm_adapter, "shim", SimpleNamespace(kv_scale_metadata=lambda *a: {}))
    events.clear()
    w.veer_drop_kv()
    assert [e for e in events if e[0] == "unmap"] == [("unmap", 4096, 512)]
    assert not m.pieces and not any(e[0] == "map" for e in events)
    assert keeper.info(a)["live"] == [0, 1, 2, 3]
    assert w.veer_restore_kv() and len(m.keeper_chunks) == 4
    events.clear()
    w.veer_xlate_source(True)
    assert m.read_only and [e for e in events if e[0] == "access"] == [("access", 4096, 512, 0, True)]
    events.clear()
    w.veer_restore_kv()
    assert not m.read_only and [e[0] for e in events] == ["access"]


def remap_worker(keeper, worker_module, monkeypatch):
    events = fake_vmm(monkeypatch)
    src, *_ = pool("C")
    dst, *_ = pool("LBNHC")
    old = [
        (i, size, keeper.alloc("kv", size, 128)["id"], 10000 + i * size) for i, size in enumerate(src.allocation_bytes)
    ]
    bid = keeper.alloc("kv", sum(dst.allocation_bytes), 128, backed=False)["id"]
    new = [(0, sum(dst.allocation_bytes), bid, 50000)]
    mapping = Mapping(50000, new[0][1], 0)
    mapping.map_scratch(128)
    p = object.__new__(KeeperPool)
    p.keeper = local_client(keeper)
    p.chunk = 128
    p.records = new
    p.ids = {50000: bid}
    p.mappings = {50000: mapping}
    w = worker_module.VeerWorker()
    w.role = "attach-translate"
    w.xlate_warmup_done = True
    w.keeper = p.keeper
    w.pools = {"kv_cache": p}
    w.xlate_old = old
    w.xlate_new = new
    w.xlate_ss = [128] * len(old)
    w.xlate_ds = [128]
    w.xlate_maps = []
    from veer.xlate_plan import chunk_remap

    remap = chunk_remap(src, w.xlate_ss, dst, w.xlate_ds)
    events.clear()
    return w, remap, events


def test_before_freeze_readonly_guard_and_constant_commit(keeper, worker_module, monkeypatch):
    w, remap, events = remap_worker(keeper, worker_module, monkeypatch)
    image = keeper.allocs
    result = w.veer_remap_prepare(remap)
    assert result["read_only"] and keeper.allocs is image
    assert all(e[-1] is True for e in events if e[0] == "map")
    assert keeper.info(w.xlate_new[0][2])["live"] == []
    for entry in (w.execute_model, w.execute_dummy_batch):
        with pytest.raises(AssertionError, match="before remap injection"):
            entry(None)
    with pytest.raises(AssertionError, match="before ownership commit"):
        w.veer_xlate_enable()
    events.clear()
    result = w.veer_xlate_release([], True)
    assert [x[0] for x in events] == ["access"]
    assert result["commit_s"] >= 0 and result["access_s"] >= 0
    assert keeper.allocs is not image and keeper.get("xlate_source_released")["value"]
    assert all(keeper.info(r[2])["live"] == [] for r in w.xlate_old)
    with pytest.raises(AssertionError):
        w.execute_dummy_batch()
    assert w.veer_xlate_enable() and not w.xlate_forward_guard
    w.pools["kv_cache"].assert_backed()


def test_remap_refuses_before_warmup_or_incomplete_plan(keeper, worker_module, monkeypatch):
    w, remap, events = remap_worker(keeper, worker_module, monkeypatch)
    w.xlate_warmup_done = False
    with pytest.raises(AssertionError, match="warm-up"):
        w.veer_remap_prepare(remap)
    assert not events
    w.xlate_warmup_done = True
    with pytest.raises(AssertionError):
        w.veer_remap_prepare(remap[:-1])
    assert not events and not keeper.moves


@interpreted
@pytest.mark.parametrize("family", ["P", "C", "LBNHC", "BLNHC"])
def test_selective_zero_is_exact_complement(family):
    from veer.kvxlate.kernel import zero_byte_ranges
    from veer.kvxlate.reference import logical

    layout, bases, *_ = pool(family)
    for b in bases:
        b.fill_(7)
    sizes = [128] * len(bases)
    chunks = [(a, c) for a, n in enumerate(layout.allocation_bytes) for c in range(n // 128)]
    spans = list(unwritten(write_pattern(layout), sizes, chunks, [1, 3, 5]))
    ranges = [(bases[a].data_ptr() + lo, hi - lo) for a, lo, hi in spans]
    zero_byte_ranges(ranges, "cpu")
    assert (logical(layout, bases, [1, 3, 5]) == 7).all()
    assert not logical(layout, bases, [0, 2, 4, 6, 7]).count_nonzero()
    written = 3 * layout.num_layers * 2 * layout.block_size * layout.num_kv_heads * layout.head_size * layout.itemsize
    assert sum(hi - lo for a, lo, hi in spans) == sum(layout.allocation_bytes) - written


@interpreted
def test_selective_zero_covers_layout_holes_and_allocator_padding():
    from veer.kvxlate import KVLayout
    from veer.kvxlate.kernel import zero_byte_ranges

    layout = KVLayout(
        1, 3, 2, 1, 2, "float16", [128], [[0, 0]], [[0, 16]], [[[16, 4, 0, 1, 0], [16, 4, 0, 1, 0]]], [[1, 1]]
    )
    data = torch.full((128,), 7, dtype=torch.uint8)
    spans = list(unwritten(write_pattern(layout), [64], [(0, 0), (0, 1)], [1]))
    zero_byte_ranges([(data.data_ptr() + lo, hi - lo) for a, lo, hi in spans], "cpu")
    expected = torch.zeros_like(data)
    for lo in (32, 40, 48, 56):
        expected[lo : lo + 4] = 7
    assert torch.equal(data, expected)


@interpreted
def test_real_worker_batches_sparse_waves_without_rezeroing_live_data(keeper, worker_module, monkeypatch):
    from veer.kvxlate.reference import logical

    fake_vmm(monkeypatch)
    src, sb, *_ = pool("P")
    dst, db, *_ = pool("BLNHC")
    for b in sb:
        b.uniform_(-1, 1)
    for b in db:
        b.fill_(77)
    saved = [b.clone() for b in sb]
    k = local_client(keeper)
    old = [
        (i, t.numel() * t.element_size(), keeper.alloc("kv", t.numel() * t.element_size(), 128)["id"], t.data_ptr())
        for i, t in enumerate(sb)
    ]
    new = [
        (
            i,
            t.numel() * t.element_size(),
            keeper.alloc("kv", t.numel() * t.element_size(), 128, backed=False)["id"],
            t.data_ptr(),
        )
        for i, t in enumerate(db)
    ]
    p = object.__new__(KeeperPool)
    p.keeper = k
    p.chunk = 128
    p.records = new
    p.ids = {r[3]: r[2] for r in new}
    p.mappings = {r[3]: Mapping(r[3], r[1], 0) for r in new}
    for m in p.mappings.values():
        m.map_scratch(128)
    w = worker_module.VeerWorker()
    w.keeper = k
    w.pools = {"kv_cache": p}
    w.xlate_src, w.xlate_dst = src, dst
    w.xlate_old, w.xlate_new = old, new
    w.xlate_ss, w.xlate_ds = [128] * len(old), [128] * len(new)
    w.xlate_sb = torch.tensor([r[3] for r in old])
    w.xlate_db = torch.tensor([r[3] for r in new])
    w.xlate_maps = [Mapping(r[3], r[1], 0, read_only=True) for r in old]
    for m, r in zip(w.xlate_maps, old):
        m.map_keeper(k, r[2])
    plan = plan_waves(src, w.xlate_ss, dst, w.xlate_ds, list(range(8)), 512)
    assert len(plan.waves) > 1
    w.veer_xlate_prepare([list(wave.block_ids) for wave in plan.waves], True)
    live = {1, 3, 5}
    for i, wave in enumerate(plan.waves):
        result = w.veer_xlate_copy(i, [b for b in wave.block_ids if b in live], wave.target_chunks)
        assert all(result[key] >= 0 for key in ("import_s", "map_s", "zero_s", "kernel_s"))
        assert w.veer_xlate_release(wave.source_chunks)["release_s"] >= 0
        for a, c in wave.source_chunks:
            sb[a].view(torch.uint8).flatten()[c * 128 : (c + 1) * 128].fill_(255)
    assert w.veer_xlate_close()
    assert torch.equal(logical(src, saved, sorted(live)), logical(dst, db, sorted(live)))
    assert not logical(dst, db, [0, 2, 4, 6, 7]).count_nonzero()


def test_injection_unpin_enables_only_committed_workers(shim_module, monkeypatch):
    monkeypatch.setenv("VEER_ROLE", "attach-translate")
    shim, *_ = shim_module
    events = []
    worker = SimpleNamespace(veer_xlate_enable=lambda: events.append("enable") or True)

    def rpc(fn, timeout, args):
        return [fn(worker, *args)]

    core = SimpleNamespace(
        model_executor=SimpleNamespace(collective_rpc=rpc),
        _veer_all=[1, 2],
        scheduler=SimpleNamespace(
            kv_cache_manager=SimpleNamespace(
                block_pool=SimpleNamespace(free_blocks=lambda blocks: events.append(("unpin", blocks)))
            )
        ),
    )
    assert shim.veer_unpin_all(core) == 2
    assert events == ["enable", ("unpin", [1, 2])]


def test_extent_credit_and_live_slice_are_indivisible(tmp_path, monkeypatch):
    async def run():
        src, *_ = pool("P")
        dst, *_ = pool("BLNHC")
        data = opened(src, dst, (256 << 20) + 1024)
        data["source_extents"] = [(0, 0, 4), (1, 4, 4)]
        plan = plan_waves(
            src,
            data["source_chunks"],
            dst,
            data["target_chunks"],
            list(range(8)),
            1024,
            source_extents=data["source_extents"],
        )
        for a, start, count in data["source_extents"]:
            group = {(a, c) for c in range(start, start + count)}
            assert sum(bool(group & set(w.source_chunks)) for w in plan.waves) == 1
            assert any(group <= set(w.source_chunks) for w in plan.waves)
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})

        async def call(kind, method, *args):
            if method == "veer_xlate_open":
                return [{"ok": True, **data}]
            return [{"ok": True, "free_bytes": data["free_bytes"]}]

        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        await upgrade._prepare_translation(r, SimpleNamespace(call=call))
        for live in ([], [1], [1, 6], list(range(8))):
            waves = upgrade._slice_plan(r, live)
            for a, start, count in data["source_extents"]:
                group = {(a, c) for c in range(start, start + count)}
                assert sum(bool(group & set(w.source_chunks)) for _, w in waves) == 1
                assert any(group <= set(w.source_chunks) for _, w in waves)

    asyncio.run(run())


def test_remap_plan_prepares_before_pause_and_logs_parts(tmp_path, monkeypatch):
    async def run():
        src, *_ = pool("C")
        dst, *_ = pool("LBNHC")
        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        r.engine = Engine("old", events)

        async def call(kind, method, *args):
            events.append(("new", method))
            if method == "veer_xlate_open":
                return [{"ok": True, **opened(src, dst)}]
            if method == "veer_remap_prepare":
                assert len(args[0]) == 16
            if method == "veer_xlate_release":
                assert r.xlate_release_dispatched and args == ([], True)
                return [{"ok": True, "access_s": 0.001, "commit_s": 0.002}]
            return [True]

        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        new = SimpleNamespace(call=call)
        await upgrade._prepare_translation(r, new)
        assert events[-1] == ("new", "veer_remap_prepare")
        events.clear()
        assert await upgrade._translate(r, new, []) == []
        assert events == [
            ("old", "veer_xlate_source"),
            ("new", "veer_xlate_check_source"),
            ("new", "veer_xlate_release"),
        ]
        rows = [json.loads(s) for s in (tmp_path / "router_phases.jsonl").read_text().splitlines()]
        part = next(p for p in rows if p["phase"] == "xlate_remap")
        assert part["in_pause"] and part["import_s"] == part["map_s"] == 0
        assert part["access_s"] == 0.001 and part["commit_s"] == 0.002

    asyncio.run(run())


def test_installed_v029_idle_and_dp_dummy_paths(worker_module):
    import vllm
    if tuple(map(int, vllm.__version__.split(".")[:2])) < (0, 29):
        pytest.skip("checks engine-loop APIs from vLLM 0.29 onward")
    path = Path(vllm.__file__).parent / "v1/engine/core.py"
    tree = ast.parse(path.read_text())

    def method(cls, name):
        c = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        n = next(n for n in c.body if isinstance(n, ast.FunctionDef) and n.name == name)
        n.decorator_list = []
        ns = {}
        exec(compile(ast.Module(body=[n], type_ignores=[]), str(path), "exec"), ns)
        return ns[name]

    idle = SimpleNamespace(engines_running=False, scheduler=SimpleNamespace(has_requests=lambda: False), batch_queue=[])
    assert not method("EngineCoreProc", "has_work")(idle)
    w = worker_module.VeerWorker()
    w.xlate_forward_guard = True
    dp = SimpleNamespace(
        _handle_shutdown=lambda: True,
        engines_running=True,
        _process_input_queue=lambda: None,
        _maybe_publish_request_counts=lambda: None,
        eep_scaling_state=None,
        _process_engine_step=lambda: False,
        scheduler=SimpleNamespace(has_unfinished_requests=lambda: False),
        model_executor=SimpleNamespace(is_sleeping=False),
        capture_iteration_details=lambda _: __import__("contextlib").nullcontext(),
        execute_dummy_batch=w.execute_dummy_batch,
    )
    with pytest.raises(AssertionError, match="dummy forward before remap injection"):
        method("DPEngineCoreProc", "run_busy_loop")(dp)


@pytest.mark.parametrize("control", ["unpin", "ack_outputs"])
@pytest.mark.parametrize("overlap", [False, True])
def test_retirement_control_failure_owns_nonempty_allocations(tmp_path, monkeypatch, keeper, control, overlap):
    async def run():
        events = []
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        old, new, replacement = [Engine(n, events) for n in ("old", "new", "replacement")]
        source = keeper.alloc("kv_cache", 128, 128)["id"]
        target = keeper.alloc("kv_cache", 128, 128)["id"]
        r.translating = True
        r.xlate_sources, r.xlate_targets = [[(0, 128, source)]], [[(0, 128, target)]]
        keeper.put("pool/kv_cache", r.xlate_targets[0])
        r.engine = new
        frees = []

        def call(gpu, op, **kw):
            if op == "free":
                frees.append(kw["id"])
            return getattr(keeper, op)(**kw)

        monkeypatch.setattr(upgrade, "_keeper_one", call)

        async def start(*a):
            return replacement

        monkeypatch.setattr(upgrade, "_start_new", start)
        entered, finish = asyncio.Event(), asyncio.Event()

        async def detach(*a):
            entered.set()
            await finish.wait()
            return [True]

        old.call = detach
        r.release()
        retire = asyncio.create_task(upgrade._retire(r, old))
        await entered.wait()
        error = StreamControlError(f"veer_{control}: HTTP 500 EngineDeadError")
        if overlap:
            recovery = asyncio.create_task(r._stream_failed(new, error))
            for _ in range(10):
                await asyncio.sleep(0)
            finish.set()
            await asyncio.wait_for(asyncio.gather(retire, recovery), 1)
            assert r.engine is replacement
            assert target not in keeper.allocs and frees.count(target) == 1
        else:
            finish.set()
            await retire
            assert not await r._stream_failed(new, error)
            assert r.engine is new and target in keeper.allocs
        assert frees.count(source) == 1
        assert not r.translating and r.xlate_sources == [] and r.xlate_targets == []
        assert r.admit.is_set() and r.resumed.is_set() and not r.upgrading

    asyncio.run(run())


def test_control_failure_before_upgrade_does_not_start_target(tmp_path):
    async def run():
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        r.engine = Engine("old", [])
        r.release()
        assert not await r._stream_failed(r.engine, StreamControlError("EngineDeadError"))
        assert not r.engine.dead and r.admit.is_set()

    asyncio.run(run())


def test_unback_after_successful_coalesced_preback(keeper, worker_module, monkeypatch):
    fake_vmm(monkeypatch)
    bid = keeper.alloc("kv_cache", 512, 128, backed=False)["id"]
    m = Mapping(4096, 512, 0)
    m.map_scratch(128)
    p = object.__new__(KeeperPool)
    p.keeper = local_client(keeper)
    p.chunk = 128
    p.ids = {4096: bid}
    p.mappings = {4096: m}
    p.records = [(0, 512, bid, 4096)]
    p.restore_batch([(bid, c) for c in range(4)])
    assert keeper.info(bid)["extents"] == [(0, 4)] and list(m.pieces) == [0]
    w = worker_module.VeerWorker()
    w.keeper = p.keeper
    w.pools = {"kv_cache": p}
    w.xlate_new = p.records
    assert w.veer_xlate_unback()["ok"]
    assert keeper.info(bid)["live"] == [] and not m.keeper_chunks
    assert set(m.pieces) == {0, 128, 256, 384}


def nvml(monkeypatch, old, total, threads=None):
    def memory(gpu, *a):
        if threads is not None:
            threads.append(threading.get_ident())
        return S(used=total[int(gpu)])

    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        S(
            nvmlInit=lambda: None,
            nvmlMemory_v2=2,
            nvmlDeviceGetHandleByUUID=lambda g: g,
            nvmlDeviceGetMemoryInfo=memory,
            nvmlDeviceGetComputeRunningProcesses=lambda g: [
                S(pid=10, usedGpuMemory=old[int(g)]),
                S(pid=20, usedGpuMemory=2 << 30),
            ],
        ),
    )
    monkeypatch.setattr("veer.router.os.getpgid", lambda pid: pid)


@pytest.mark.parametrize("recorded", [True, False])
def test_preback_counts_only_old_growth_and_respects_capacity(tmp_path, monkeypatch, recorded):
    async def run():
        monkeypatch.delenv("VEER_XLATE_RESERVE_MIB", raising=False)
        src, dst = (
            pool_layouts("e2", 8000, 2 << 20, layers=64, heads=2) if recorded else pool_layouts("e1", 1024, 2 << 20)
        )
        old = [3022127104, 3001483264, 3001483264, 3001483264] if recorded else [512 << 20] * 4
        total = [22466920448, 22446276608, 22446276608, 22446276608]
        free = [2684223488, 2704867328, 2704867328, 2704867328] if recorded else [1000 << 20] * 4
        r = Router({"log_dir": str(tmp_path), "gpus": ["0", "1", "2", "3"]})
        r.engine = S(proc=S(pid=10))
        r.serving_memory.append((time.time(), old))
        nvml(monkeypatch, old, total)
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": [], "bytes": {}})
        calls = []

        async def call(kind, method, *args):
            calls.append(method)
            return [
                dict(
                    ok=True,
                    source=src.to_dict(),
                    target=dst.to_dict(),
                    source_chunks=[2 << 20] * len(src.allocation_bytes),
                    target_chunks=[2 << 20],
                    free_bytes=f,
                )
                for f in free
            ]

        new = S(call=call)
        await upgrade._prepare_translation(r, new)
        await upgrade._finalize_translation(r, new)
        assert r.serving_growth_bytes == old, "new residency must not become old growth"
        assert r.xlate_prebacked is (not recorded)
        row = next(
            x
            for x in map(json.loads, (tmp_path / "router_phases.jsonl").read_text().splitlines())
            if x["phase"] == "xlate_preback"
        )
        assert row["budget_bytes"] == min(f - g for f, g in zip(free, old)) - (64 << 20)
        if recorded:
            assert row["target_bytes"] == 8388608000 > row["budget_bytes"] == -405012480
            assert row["target_bytes"] > min(free) - (64 << 20) == 2617114624
            assert "veer_xlate_preback" not in calls
        else:
            assert "veer_xlate_preback" in calls

    asyncio.run(run())


def test_nvml_sampling_stops_during_hold(tmp_path, monkeypatch):
    async def run():
        threads = []
        r = Router({"log_dir": str(tmp_path), "gpu": "0"})
        r.engine = S(proc=S(pid=10))
        nvml(monkeypatch, [100], [1000], threads)
        r.hold()
        r.start_memory_sampling()
        try:
            await asyncio.sleep(0.12)
            assert not threads, "NVML and sampler file I/O must stay out of hold"
            r.release()
            for _ in range(100):
                await asyncio.sleep(0.005)
                if threads:
                    break
            assert threads, "sampling resumes when serving resumes"
        finally:
            r.memory_sampler.cancel()
            await asyncio.gather(r.memory_sampler, return_exceptions=True)

    asyncio.run(run())


def test_preback_drops_old_and_dead_chunks_after_release(tmp_path, monkeypatch):
    async def run():
        r = Router({"log_dir": str(tmp_path), "gpu": "a", "engine_args": {}})
        src, *_ = pool("P")
        dst, *_ = pool("BLNHC")
        events = []
        old, new = Engine("old", events), Engine("new", events)
        r.engine, r.translating = old, True

        async def old_call(kind, method, *args):
            events.append(("old", method))
            if method == "veer_drop_kv":
                assert r.engine is new and r.resumed.is_set() and r.xlate_release_dispatched
            return [] if method == "veer_freeze" else [True]

        async def new_call(kind, method, *args):
            events.append(("new", method))
            if method in ("veer_xlate_open", "veer_xlate_prepare", "veer_xlate_memory"):
                return [dict(ok=True, **opened(src, dst))]
            if method == "veer_xlate_release":
                assert ("old", "veer_drop_kv") in events
                assert r.engine is new and r.resumed.is_set() and r.xlate_release_dispatched
                assert len(args[0]) == 16
            if method == "veer_inject":
                return {"records": 0}
            return [True]

        old.call, new.call = old_call, new_call
        monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
        r.serving_growth_bytes = [0]
        r.capture_serving_growth = lambda **kw: None
        await upgrade._prepare_translation(r, new)
        await upgrade._finalize_translation(r, new)
        assert r.xlate_prebacked
        assert await upgrade._pause(r, old, new, True)
        await upgrade._retire(r, old)
        assert events.count(("old", "veer_drop_kv")) == 1
        assert events.count(("new", "veer_xlate_release")) == 1
        assert ("new", "veer_xlate_copy") not in events

    asyncio.run(run())


def test_wave_zero_releases_all_allocations_in_one_keeper_call(keeper, worker_module, monkeypatch):
    fake_vmm(monkeypatch)
    w = worker_module.VeerWorker()
    w.xlate_old = [(a, 512, keeper.alloc("kv_cache", 512, 128)["id"], 4096 + a * 512) for a in range(3)]
    w.xlate_ss = [128] * 3
    w.xlate_maps = [Mapping(r[3], r[1], 0) for r in w.xlate_old]
    k = local_client(keeper)
    for rec, m in zip(w.xlate_old, w.xlate_maps):
        m.map_keeper(k, rec[2])
    calls = []

    def call(op, **kw):
        calls.append((op, kw))
        return k.call(op, **kw)

    w.keeper = S(call=call)
    assert w.veer_xlate_release([(a, c) for a in range(3) for c in range(4)])["ok"]
    assert len(calls) == 1 and calls[0][0] == "release_batch"
    assert keeper.get("xlate_source_released")["value"]
    assert all(not m.pieces for m in w.xlate_maps)


def test_same_version_retirement_accepts_worker_detach(tmp_path, worker_module):
    async def run():
        r = Router({"log_dir": str(tmp_path), "gpus": ["a", "b", "c", "d"]})
        events = []
        old, new = Engine("0.28.0", events), Engine("0.28.0", events)
        r.engine, r.translating = new, False
        workers = [worker_module.VeerWorker() for _ in range(4)]
        for w in workers:
            w.kv_desc = {"layers": [{"alloc": 0}]}
            w.pools = {"kv_cache": S(deactivate=lambda indices: events.append(("detach", indices)))}

        async def call(kind, method, *args):
            return [getattr(w, method)(*args) for w in workers]

        old.call = call
        await upgrade._retire(r, old)
        rows = list(map(json.loads, (tmp_path / "router_phases.jsonl").read_text().splitlines()))
        assert "old_detached" in [x["phase"] for x in rows]
        assert "old_detach_failed" not in [x["phase"] for x in rows]
        assert old.dead and not new.dead

    asyncio.run(run())


def test_visible_devices_are_indices_before_0_24(monkeypatch):
    import subprocess
    from types import SimpleNamespace
    from veer import router

    out = "0, GPU-a\n1, GPU-b\n2, GPU-c\n3, GPU-d\n"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out))
    c = {"gpus": ["GPU-c", "GPU-a"]}
    assert router.visible(c, "0.22.1") == {"CUDA_VISIBLE_DEVICES": "2,0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    assert router.visible(c, "0.25.1") == {"CUDA_VISIBLE_DEVICES": "GPU-c,GPU-a"}
