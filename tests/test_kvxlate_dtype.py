"""KV dtype change (16-bit <-> FP8): conversion bits, refusals, plans with more target blocks, sm_120 codegen."""

import asyncio
import contextlib
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

interpreted = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason='kernels run on CPU tensors: CUDA_VISIBLE_DEVICES= python -m pytest tests -m "not gpu"',
)
requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

from test_kvxlate_layout import addresses, bits, make_pool, random_bits
import veer.kvxlate.kernel as kernel
from veer import upgrade
from veer.kvxlate.kernel import prepare_translation, translate
from veer.kvxlate.reference import dequantize, logical, offsets, quantize, scatter_logical
from veer.kvxlate.waves import _chunks
from veer.router import Router
from veer.vllm_adapter import kv
from veer.vllm_adapter.verify import Verifier

FP8 = dict(fp8_format="float8_e4m3fn", scales=[[1.0, 1.0]] * 2)


def run_code(code, tmp_path, **env):
    env = {**os.environ, "TRITON_INTERPRET": "0", "TRITON_CACHE_DIR": str(tmp_path),
           "PYTHONPATH": str(Path(__file__).resolve().parents[1]), "PYTHONDONTWRITEBYTECODE": "1", **env}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@interpreted
@pytest.mark.parametrize("source", ("float16", "bfloat16"))
@pytest.mark.parametrize("target", ("float8_e4m3fn", "float8_e5m2"))
def test_all_16bit_finite_values_fp8_rounding_clamping_and_subnormals(source, target):
    src, sb, _ = make_pool("KBNHD", source, l=1, b=32)
    dst, db, _ = make_pool("BNHC", "uint8", l=1, b=32, fp8_format=target, scales=[[1.0, 1.0]])
    x = torch.arange(65536).to(torch.int16).view(getattr(torch, source))
    x = torch.where(torch.isnan(x), 0, x).reshape(1, 1, 32, 16, 2, 64).expand(1, 2, 32, 16, 2, 64)
    scatter_logical(src, sb, range(32), x)
    translate(src, addresses(sb), dst, addresses(db), range(32), range(32))
    assert torch.equal(bits(logical(dst, db, range(32))), bits(quantize(dst, x.float())))


@interpreted
@pytest.mark.parametrize("source", ("float8_e4m3fn", "float8_e5m2"))
@pytest.mark.parametrize("target", ("bfloat16", "float16"))
def test_all_fp8_codes_dequantize(source, target):
    src, sb, _ = make_pool("BNHC", "uint8", l=1, b=1, n=1, h=1, d=256, fp8_format=source, scales=[[0.3, 1.7]])
    dst, db, _ = make_pool("KBNHD", target, l=1, b=1, n=1, h=1, d=256)
    x = torch.arange(256).to(torch.uint8).reshape(1, 1, 1, 1, 1, 256).expand(1, 2, 1, 1, 1, 256)
    scatter_logical(src, sb, [0], x)
    translate(src, addresses(sb), dst, addresses(db), [0], [0])
    expected = quantize(dst, dequantize(src, x))
    got = logical(dst, db, [0])
    valid = ~torch.isnan(expected)
    assert torch.equal(torch.isnan(got), ~valid)
    assert torch.equal(got[valid].view(torch.int16), expected[valid].view(torch.int16))


@interpreted
@pytest.mark.parametrize("forward", (True, False))
def test_verifier_detects_a_byte_flip_after_a_conversion_wave(forward):
    pools = [make_pool("LBHNC", b=5, n=5, h=2), make_pool("BHNC", "uint8", b=5, n=5, h=2, fp8_format="float8_e4m3fn",
                                                          scales=[[[0.3, 0.5], [1.7, 0.9]]] * 3)]
    (src, sb, _), (dst, db, _) = pools if forward else pools[::-1]
    random_bits(sb)
    for t in sb:
        if src.itemsize == 2:
            t.view(torch.bfloat16).copy_(torch.randn(t.numel() // 2, generator=torch.Generator().manual_seed(3)))
        else:
            t[(t & 0x7f) == 0x7f] = 0
    si, di = [4, 0, 2], [1, 3, 0]
    prepared = prepare_translation(src, addresses(sb), dst, addresses(db), si, di)
    assert not dict(prepared._full._options)["RAW"]
    verifier = Verifier(prepared)
    verifier.warmup()
    wave = prepared.prepare_wave(0, len(si))
    wave.run()
    verifier.run(wave)
    assert torch.equal(bits(logical(dst, db, di)), bits(quantize(dst, dequantize(src, logical(src, sb, si)))))
    offset = offsets(dst, 2, 1, [di[-1]])[0, dst.block_size - 1, -1, -1].item() * dst.itemsize
    db[dst.alloc[2][1]][offset] ^= 1
    with pytest.raises(AssertionError, match="differs"):
        verifier.run(wave)
    db[dst.alloc[2][1]][offset] ^= 1
    verifier.run(wave)


def descriptor(dtype, blocks, backend, kv_dtype, scales=None, n=16, h=1, d=8, layers=2):
    buffer = torch.empty(blocks, layers, n, h, 2 * d, dtype=dtype)
    views = [buffer[:, i].permute(0, 2, 1, 3) for i in range(layers)]
    records = [(0, buffer.untyped_storage().nbytes(), 100, buffer.data_ptr())]
    desc = kv.kv_descriptor(views, records, n, blocks, {"backends": [backend], "kv_dtypes": [kv_dtype], "layout": "NHD"},
                            "B H N C")
    if dtype == torch.uint8:
        desc.update(fp8_format="float8_e4m3fn", scales=scales)
    return desc, records


def test_translation_reasons_permit_bf16_fp8_with_scales_and_more_target_blocks():
    old, old_records = descriptor(torch.bfloat16, 4, "FLASH_ATTN", "auto")
    new, new_records = descriptor(torch.uint8, 8, "FLASHINFER", "fp8", scales=[[1.0, 1.0]] * 2)
    assert kv.translation_reasons(old, new, old_records, new_records) == []
    back, back_records = descriptor(torch.bfloat16, 8, "FLASH_ATTN", "auto")
    assert kv.translation_reasons(new, back, new_records, back_records) == []
    unscaled, unscaled_records = descriptor(torch.uint8, 8, "FLASHINFER", "fp8")
    assert kv.translation_reasons(old, unscaled, old_records, unscaled_records) == [
        "KV dtype float8_e4m3fn target without scales"]
    assert kv.translation_reasons(new, old, new_records, old_records) == ["KV num_blocks shrinks (8 vs 4)"]
    scaled, scaled_records = descriptor(torch.uint8, 8, "FLASHINFER", "fp8", scales=[[1.0, [1.0]], [0.5, [1.0]]])
    assert kv.translation_reasons(scaled, back, scaled_records, back_records) == [
        "KV dtype float8_e4m3fn source with scales other than 1.0"]


@pytest.mark.parametrize("names,kv_dtype,refusal", [
    ({"model.layers.0.self_attn.k_proj.weight": {}}, "fp8", None),
    ({"model.layers.0.self_attn.k_proj.weight": {}}, "fp8_e5m2", None),
    ({"model.layers.0.self_attn.k_scale": {}}, "fp8", "checkpoint KV scales"),
    ({"model.layers.0.self_attn.v_proj.output_scale": {}}, "fp8", "checkpoint KV scales"),
    ({}, "fp8", "checkpoint tensor list unreadable"),
    (OSError("no index"), "fp8", "checkpoint tensor list unreadable: no index"),
    ({"model.layers.0.self_attn.k_proj.weight": {}}, "int8_per_token_head", "unsupported target KV dtype"),
])
def test_preflight_bf16_to_fp8_selects_translate_unless_the_checkpoint_has_kv_scales(monkeypatch, names, kv_dtype,
                                                                                    refusal):
    from veer.vllm_adapter import preflight

    old_desc, old_records = descriptor(torch.bfloat16, 4, "FLASH_ATTN", "auto")
    model = torch.nn.Module()
    model.attn_backend = SimpleNamespace(get_name=lambda: "FLASHINFER")
    model.kv_cache_dtype = kv_dtype

    def unresolved():
        raise ValueError("unresolved")

    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16, num_gpu_blocks_override=8, get_resolved_kv_cache_layout=unresolved),
        model_config=SimpleNamespace(dtype=torch.bfloat16, quantization="fp8", model="model", revision=None),
    )
    metadata = {"weight_table": {}, "kv_descriptor": old_desc, "pool/kv_cache": old_records,
                "weight_image_version": "0.30.0"}
    monkeypatch.setattr(
        preflight, "Keeper", lambda rank: SimpleNamespace(call=lambda op, **kw: {"value": metadata[kw["key"]]})
    )
    monkeypatch.setattr(preflight, "load_shim", lambda: SimpleNamespace(
        meta_build=lambda device: contextlib.nullcontext(),
        set_default_torch_dtype=lambda dtype: contextlib.nullcontext(),
        weight_state=lambda model: {},
        older_weight_reasons=lambda *a: [],
        kv_geometry=lambda model: [(1, 8)] * 2,
    ))

    def module(name, **attrs):
        mod = ModuleType(name)
        vars(mod).update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    module("vllm", __version__="0.31.0")
    module("vllm.config", set_current_vllm_config=lambda config: contextlib.nullcontext())
    module("vllm.engine.arg_utils", AsyncEngineArgs=lambda **kw: SimpleNamespace(create_engine_config=lambda: config))
    module("vllm.model_executor.model_loader.utils", initialize_model=lambda **kw: model)
    module("vllm.distributed", ensure_model_parallel_initialized=lambda *a, **kw: None,
           init_distributed_environment=lambda *a, **kw: None)
    def metadata_names(model, revision=None):
        if isinstance(names, Exception):
            raise names
        return names

    module("vllm.transformers_utils.config", get_safetensors_params_metadata=metadata_names)
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    verdict = preflight.check_rank({}, 0, 1, 1234)
    if refusal is None or refusal.startswith("checkpoint"):
        assert not verdict["kv"] and verdict["kv_translate"]
    if refusal is None:
        assert not verdict["weights"] and upgrade._reuse(SimpleNamespace(compat=verdict))[0] == "translate"
    elif refusal.startswith("checkpoint"):
        assert refusal in verdict["weights"][-1] and upgrade._reuse(SimpleNamespace(compat=verdict))[0] == "none"
    else:
        assert not verdict["kv_translate"] and refusal in verdict["kv"][-1]


def test_fp8_target_with_twice_the_blocks_backs_every_target_chunk(tmp_path, monkeypatch):
    src, *_ = make_pool("BHNC", b=8, n=16, h=1, d=128, l=2)
    dst, *_ = make_pool("BHNC", "uint8", b=16, n=16, h=1, d=128, l=2, **FP8)
    assert dst.allocation_bytes == src.allocation_bytes
    data = dict(source=src.to_dict(), target=dst.to_dict(), source_chunks=[16384] * 2, target_chunks=[16384] * 2,
                free_bytes=1 << 20)
    backs = []

    async def call(kind, method, *args):
        if method == "veer_xlate_open":
            return [{"ok": True, **data}]
        if method in ("veer_xlate_prepare", "veer_xlate_memory"):
            return [{"ok": True, "free_bytes": data["free_bytes"]}]
        if method == "veer_xlate_preback":
            backs.extend(args[0])
        return [True]

    async def run():
        r = Router({"log_dir": str(tmp_path), "gpu": "a"})
        new = SimpleNamespace(call=call)
        await upgrade._prepare_translation(r, new)
        assert r.xlate_remap is None and r.xlate_plan.peak_extra_bytes <= r.xlate_budget
        assert [b for w in r.xlate_plan.waves for b in w.block_ids] == list(range(8))
        everything = sorted(_chunks(dst, data["target_chunks"]))
        assert len(everything) == 8
        for live in ([], [1, 6], list(range(8))):
            waves = upgrade._slice_plan(r, live)
            assert sorted(c for _, w in waves for c in w.target_chunks) == everything
            assert [b for _, w in waves for b in w.block_ids] == live
        r.serving_growth_bytes = [0]
        r.capture_serving_growth = lambda **kw: None
        await upgrade._finalize_translation(r, new)
        assert r.xlate_prebacked and sorted(map(tuple, backs)) == everything

    monkeypatch.setenv("VEER_XLATE_RESERVE_MIB", "0")
    monkeypatch.setattr(upgrade, "_keeper_one", lambda *a, **kw: {"value": []})
    asyncio.run(run())


def test_fp8_to_bf16_at_the_same_block_count_is_refused_without_the_memory(monkeypatch):
    src, *_ = make_pool("BHNC", "uint8", b=8, n=16, h=1, d=128, l=2, **FP8)
    dst, *_ = make_pool("BHNC", b=8, n=16, h=1, d=128, l=2)
    growth = sum(dst.allocation_bytes) - sum(src.allocation_bytes)
    monkeypatch.setenv("VEER_XLATE_RESERVE_MIB", "0")
    opened = dict(source=src.to_dict(), target=dst.to_dict(), source_chunks=[16384] * 2, target_chunks=[16384] * 2)
    upgrade._wave_plan([dict(opened, free_bytes=sum(dst.allocation_bytes))], list(range(8)))
    with pytest.raises(ValueError, match="full target pool needs"):
        upgrade._wave_plan([dict(opened, free_bytes=growth - 1)], list(range(8)))


def test_sm120_codegen_conversion_raw_and_single_token_blocks(tmp_path):
    cases = []
    for n in (16, 1):
        bf16, sb, _ = make_pool("BHNC", n=n, h=1, d=128, l=2, b=4)
        e4m3, db, _ = make_pool("BHNC", "uint8", n=n, h=1, d=128, l=2, b=4, **FP8)
        for src, a, dst, b in ((bf16, sb, e4m3, db), (e4m3, db, bf16, sb), (bf16, sb, bf16, sb)):
            cases.append(kernel._slab_options(src, dst, kernel._bases(src, addresses(a)), kernel._bases(dst, addresses(b)),
                                              src.format == dst.format))
    assert all(c["RN"] >= 2 for c in cases)
    run_code(rf"""
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from veer.kvxlate.kernel import _translate_slabs
from veer.vllm_adapter.verify import _verify_slabs
sig = {{s: '*i64' for s in ('SB','DB','SM','DM','SI','DI','Layers')}}
sig.update(SS='*fp32', DS='*fp32', count='i64')
for opts in {cases!r}:
    ptx = triton.compile(ASTSource(_translate_slabs, sig, opts), target=GPUTarget('cuda',120,32)).asm['ptx']
    assert ('div.rn.f32' in ptx) != opts['RAW'] and 'div.full.f32' not in ptx
    assert opts['SN'] == 1 or 'ld.global.v4.b32' in ptx and 'st.global.v4.b32' in ptx
    verified = triton.compile(ASTSource(_verify_slabs, dict(sig, Error='*i32'), opts), target=GPUTarget('cuda',120,32))
    assert 'atom.global' in verified.asm['ptx'] or 'red.global' in verified.asm['ptx']
""", tmp_path, CUDA_VISIBLE_DEVICES="")


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("fmt,name", (("float8_e4m3fn", "fp8"), ("float8_e5m2", "fp8_e5m2")))
@pytest.mark.parametrize("scales", ((1.0, 1.0), (0.3, 1.7)))
def test_gpu_bytes_equal_vllm_reshape_and_cache_flash_and_back(tmp_path, fmt, name, scales):
    run_code(rf"""
import torch
import vllm._custom_ops
from veer.kvxlate import KVLayout, allocation_tensors
from veer.kvxlate.kernel import translate

def addresses(views):
    return torch.tensor([t.data_ptr() for t in allocation_tensors(views)], dtype=torch.int64, device='cuda')

B, N, H, D = 512, 16, 1, 128
ks, vs = {scales!r}
patterns = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
patterns = torch.where(torch.isnan(patterns), 0, patterns).cuda().repeat(B * N * D // 65536)
g = torch.Generator(device='cuda').manual_seed(5)
noise = (torch.randn(B * N * D, generator=g, device='cuda') * 300).to(torch.bfloat16)
values = torch.cat([patterns, noise])
x = values[torch.randperm(values.numel(), generator=g, device='cuda')].reshape(B, H, N, 2 * D)
y = torch.full((B, H, N, 2 * D), 0xA5, dtype=torch.uint8, device='cuda')
src = KVLayout.from_views([x], 'B H N C')
dst = KVLayout.from_views([y], 'B H N C', scales=[[ks, vs]], fp8_format='{fmt}')
translate(src, addresses([x]), dst, addresses([y]), range(B), range(B))
reference = torch.zeros_like(y)
k_cache, v_cache = reference.transpose(1, 2).split(D, -1)
key, value = (t.contiguous() for t in x.transpose(1, 2).reshape(B * N, H, 2 * D).split(D, -1))
torch.ops._C_cache_ops.reshape_and_cache_flash(key, value, k_cache, v_cache,
    torch.arange(B * N, dtype=torch.int64, device='cuda'), '{name}',
    torch.tensor(ks, device='cuda'), torch.tensor(vs, device='cuda'))
torch.cuda.synchronize()
assert torch.equal(y, reference), int((y != reference).sum())
codes = torch.arange(B * H * N * 2 * D, device='cuda').remainder(256).to(torch.uint8).reshape(B, H, N, 2 * D)
z = torch.empty(B, H, N, 2 * D, dtype=torch.bfloat16, device='cuda')
translate(KVLayout.from_views([codes], 'B H N C', scales=[[ks, vs]], fp8_format='{fmt}'), addresses([codes]),
          KVLayout.from_views([z], 'B H N C'), addresses([z]), range(B), range(B))
scale = torch.tensor([ks] * D + [vs] * D, device='cuda')
expected = (codes.view(torch.{fmt}).float() * scale).to(torch.bfloat16)
nan = torch.isnan(expected)
torch.cuda.synchronize()
assert torch.equal(torch.isnan(z), nan)
assert torch.equal(z.view(torch.int16)[~nan], expected.view(torch.int16)[~nan])
""", tmp_path)


@pytest.mark.gpu
@requires_gpu
def test_gpu_non_power_of_two_scales_and_warmed_wave_counts(tmp_path):
    run_code(r"""
import torch
from veer.kvxlate import KVLayout, allocation_tensors
from veer.kvxlate.kernel import prepare_translation, warmup, _translate_slabs

def addresses(views):
    return torch.tensor([t.data_ptr() for t in allocation_tensors(views)], dtype=torch.int64, device='cuda')

x = torch.arange(65536).to(torch.int16).view(torch.float16)
x = torch.nan_to_num(x, nan=0, posinf=65504, neginf=-65504).reshape(512, 1, 1, 128).cuda()
for fmt in ('float8_e4m3fn', 'float8_e5m2'):
    y = torch.empty_like(x, dtype=getattr(torch, fmt))
    src = KVLayout.from_views([x], 'B N H C')
    dst = KVLayout.from_views([y], 'B N H C', scales=[[0.3, 1.7]])
    prepared = prepare_translation(src, addresses([x]), dst, addresses([y]), range(512), range(512))
    waves = [prepared.prepare_wave(a, b) for a, b in ((0, 1), (1, 17), (17, 34), (34, 512))]
    warmup(prepared)
    def no_compile(*args, **kwargs):
        raise AssertionError('wave compiled after warmup')
    original_compile = _translate_slabs.__dict__.get('compile')
    _translate_slabs.compile = no_compile
    for wave in waves:
        wave.run()
    torch.cuda.synchronize()
    _translate_slabs.compile = original_compile
    scales = torch.tensor([0.3, 1.7], device='cuda').repeat_interleave(64)
    expected = (x.float() / scales).clamp(-torch.finfo(y.dtype).max, torch.finfo(y.dtype).max).to(y.dtype)
    assert torch.equal(y.view(torch.uint8), expected.view(torch.uint8))
""", tmp_path)
