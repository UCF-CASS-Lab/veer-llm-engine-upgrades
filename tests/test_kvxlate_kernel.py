import os

import pytest
import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

interpreted = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason='kernels run on CPU tensors: CUDA_VISIBLE_DEVICES= python -m pytest tests -m "not gpu"',
)

from test_kvxlate_layout import FAMILIES, addresses, bits, make_pool, random_bits
import veer.kvxlate.kernel as kernel
from veer.kvxlate import KVLayout, allocation_tensors
from veer.kvxlate.kernel import translate
from veer.kvxlate.reference import logical, scatter_logical

COPYABLE = tuple(f for f in FAMILIES if f != "V0")


@interpreted
@pytest.mark.parametrize("source", COPYABLE)
@pytest.mark.parametrize("target", COPYABLE)
@pytest.mark.parametrize("remap", (False, True))
def test_all_layout_pairs_raw_bits_and_poison(source, target, remap):
    src, sb, _ = make_pool(source)
    dst, db, _ = make_pool(target)
    random_bits(sb)
    before = [t.clone() for t in sb]
    for base in db:
        base.fill_(0xA5)
    gen = torch.Generator().manual_seed(82)
    sp = torch.randperm(20, generator=gen)[:5].tolist()
    dp = torch.randperm(20, generator=gen)[:5].tolist() if remap else sp
    expected = [t.clone() for t in db]
    values = logical(src, sb, sp)
    scatter_logical(dst, expected, dp, values)
    translate(src, addresses(sb), dst, addresses(db), sp, dp)
    assert torch.equal(bits(logical(dst, db, dp)), bits(values))
    assert all(torch.equal(a, b) for a, b in zip(db, expected))
    assert all(torch.equal(a, b) for a, b in zip(sb, before))


@interpreted
def test_planted_fault_is_detected():
    src, sb, _ = make_pool("KBNHD")
    dst, db, _ = make_pool("BLNHC")
    random_bits(sb)
    translate(src, addresses(sb), dst, addresses(db), [2, 4], [3, 7])
    expected = bits(logical(src, sb, [2, 4]))
    assert torch.equal(bits(logical(dst, db, [3, 7])), expected)
    off = dst.base[1][1] + 7 * dst.strides[1][1][0] * dst.itemsize
    db[dst.alloc[1][1]][off] ^= 1
    assert torch.count_nonzero(bits(logical(dst, db, [3, 7])) != expected) == 1


@interpreted
@pytest.mark.parametrize("dtype", ("float16", "float8_e4m3fn", "float8_e5m2", "uint8"))
def test_raw_all_storage_dtypes(dtype):
    kw = dict(fp8_format="float8_e5m2") if dtype == "uint8" else {}
    if dtype != "float16":
        kw["scales"] = [[1.0, 1.0]] * 3
    src, sb, _ = make_pool("KBNHD", dtype, **kw)
    dst, db, _ = make_pool("BHNC", dtype, **kw)
    random_bits(sb)
    for base in db:
        base.fill_(0xA5)
    values = logical(src, sb, [1, 8, 13])
    translate(src, addresses(sb), dst, addresses(db), [1, 8, 13], [4, 9, 12])
    assert torch.equal(bits(logical(dst, db, [4, 9, 12])), bits(values))


@interpreted
def test_masked_tails_layers_and_noncontiguous_views():
    src, sb, tensor = make_pool("BLNHC", n=3, h=3, d=7)
    src = KVLayout.from_views(list(tensor.unbind(1)), "B N H C")
    assert len(allocation_tensors(list(tensor.unbind(1)))) == 1
    dst, db, _ = make_pool("KBNHD", n=3, h=3, d=7)
    random_bits(sb)
    for base in db:
        base.fill_(0xA5)
    expected = logical(dst, db, range(20))
    values = logical(src, sb, [5, 2, 13])
    expected[0, :, [1, 7, 15]] = values[0]
    expected[2, :, [1, 7, 15]] = values[2]
    translate(src, addresses(sb), dst, addresses(db), [5, 2, 13], [1, 7, 15], layers=[2, 0])
    assert torch.equal(bits(logical(dst, db, range(20))), bits(expected))


@interpreted
@pytest.mark.parametrize(
    "fault", ("bounds", "duplicate", "count", "alias", "dtype", "layers", "blocksize", "kv_dtype", "packed")
)
def test_bad_translation_inputs_refused(fault):
    src, sb, _ = make_pool("BNHC")
    dst, db, _ = make_pool("BHNC", n=32 if fault == "blocksize" else 16)
    sp, dp, kw = [1, 2], [3, 4], {}
    if fault == "bounds":
        sp = [-1, 20]
    elif fault == "duplicate":
        dp = [3, 3]
    elif fault == "count":
        dp = [3]
    elif fault == "alias":
        db = sb
    elif fault == "dtype":
        sp = torch.tensor(sp, dtype=torch.float32)
    elif fault == "layers":
        kw["layers"] = [1, 1]
    elif fault == "kv_dtype":
        dst, db, _ = make_pool("BHNC", "float8_e4m3fn")
    elif fault == "packed":
        src, sb, _ = make_pool("V0")
    match = {"kv_dtype": "explicit scales", "packed": "D-contiguous"}.get(fault)
    with pytest.raises(ValueError, match=match):
        translate(src, addresses(sb), dst, addresses(db), sp, dp, **kw)


@interpreted
def test_launch_count_and_empty_selection(monkeypatch):
    launches = []

    class Counted:
        def __init__(self, original):
            self.original = original

        def __getitem__(self, grid):
            def call(*args, **kwargs):
                launches.append(grid)
                return self.original[grid](*args, **kwargs)

            return call

    monkeypatch.setattr(kernel, "_translate_slabs", Counted(kernel._translate_slabs))
    src, sb, _ = make_pool("BNHC")
    dst, db, _ = make_pool("BLNHC")
    translate(src, addresses(sb), dst, addresses(db), [2, 3], [7, 9])
    assert len(launches) == 1
    launches.clear()
    translate(src, addresses(sb), dst, addresses(db), [], [])
    assert launches == []


@interpreted
def test_execute_planned_waves_and_poison_released_source_chunks():
    from veer.kvxlate import plan_waves

    src, sb, _ = make_pool("KBNHD")
    dst, db, _ = make_pool("BLNHC")
    random_bits(sb)
    for base in db:
        base.fill_(0xA5)
    blocks = [1, 3, 5, 6, 9, 11, 12, 13, 17, 19]
    expected = [t.clone() for t in db]
    scatter_logical(dst, expected, blocks, logical(src, sb, blocks))
    plan = plan_waves(src, 16384, dst, 49152, blocks, 98304)
    for wave in plan.waves:
        translate(src, addresses(sb), dst, addresses(db), wave.block_ids, wave.block_ids)
        for a, c in wave.source_chunks:
            sb[a][c * 16384 : (c + 1) * 16384].fill_(0xE1)
    assert all(torch.equal(a, b) for a, b in zip(db, expected))


@interpreted
def test_padding_is_neither_read_as_data_nor_overwritten():
    src, sb, _ = make_pool("BHNC")
    random_bits(sb)
    tensors = [torch.empty(20, 16, 2, 136, dtype=torch.bfloat16)[..., 4:132] for _ in range(3)]
    dst, db = KVLayout.from_views(tensors, "B N H C"), allocation_tensors(tensors)
    for base in db:
        base.fill_(0xA5)
    expected = [t.clone() for t in db]
    scatter_logical(dst, expected, [1, 7], logical(src, sb, [2, 9]))
    translate(src, addresses(sb), dst, addresses(db), [2, 9], [1, 7])
    assert all(torch.equal(a, b) for a, b in zip(db, expected))


@interpreted
def test_prepared_translation_hot_path_and_warmup(monkeypatch):
    src, sb, _ = make_pool("KBNHD")
    dst, db, _ = make_pool("BNHC")
    random_bits(sb)
    blocks = [0, 1, 2, 3]
    session = kernel.prepare_translation(src, addresses(sb), dst, addresses(db), blocks, blocks)
    waves = [session.prepare_wave(0, 1), session.prepare_wave(1, 4), session.prepare_wave(4, 4)]
    expected = logical(src, sb, blocks)
    compiled = []

    class Counted:
        def __init__(self, original):
            self.original = original

        def warmup(self, *args, **kw):
            compiled.append(kw)

        def __getitem__(self, grid):
            return self.original[grid]

    monkeypatch.setattr(kernel, "_translate_slabs", Counted(kernel._translate_slabs))
    kernel.warmup(session)
    assert len(compiled) == 1 and min(*compiled[0]["SV"], *compiled[0]["DV"]) > 1

    def forbidden(*args, **kwargs):
        raise AssertionError("host work in the prepared wave hot path")

    src.base[0][0] += 2
    with monkeypatch.context() as m:
        for name in ("_bases", "_slab_metadata", "_ids", "_slab_options"):
            m.setattr(kernel, name, forbidden)
        m.setattr(torch, "equal", forbidden)
        m.setattr(torch.Tensor, "cpu", forbidden)
        m.setattr(torch.Tensor, "tolist", forbidden)
        for wave in waves:
            wave.run()
    assert torch.equal(bits(logical(dst, db, blocks)), bits(expected))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for numerical and warmup validation")
def test_gpu_raw_copy_and_warmed_wave_counts(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    code = r"""
import torch
from veer.kvxlate import KVLayout, allocation_tensors
from veer.kvxlate.kernel import prepare_translation, warmup, _translate_slabs
from veer.kvxlate.reference import logical
from veer.vllm_adapter.verify import Verifier

def addresses(views):
    return torch.tensor([t.data_ptr() for t in allocation_tensors(views)], dtype=torch.int64, device='cuda')

B, N, H, D, L = 512, 16, 1, 128, 4
pairs = [
    ([torch.empty(2, B, N, H, D, dtype=torch.bfloat16, device='cuda') for _ in range(L)], 'K B N H D',
     [torch.empty(B, 2, N, H, D, dtype=torch.bfloat16, device='cuda') for _ in range(L)], 'B K N H D'),
    ([torch.empty(B, 2, N, H, D, dtype=torch.bfloat16, device='cuda') for _ in range(L)], 'B K N H D',
     [torch.empty(B, N, H, 2 * D, dtype=torch.bfloat16, device='cuda').permute(0, 2, 1, 3) for _ in range(L)], 'B H N C'),
]
for s, sl, d, dl in pairs:
    for t in s:
        t.view(torch.int16).random_()
    src, dst = KVLayout.from_views(s, sl, axis_order_verified=True), KVLayout.from_views(d, dl, axis_order_verified=True)
    blocks = list(range(B))
    prepared = prepare_translation(src, addresses(s), dst, addresses(d), blocks, blocks)
    waves = [prepared.prepare_wave(a, b) for a, b in ((0, 1), (1, 17), (17, 34), (34, B))]
    warmup(prepared)
    verifier = Verifier(prepared)
    verifier.warmup()
    def no_compile(*args, **kwargs):
        raise AssertionError('wave compiled after warmup')
    original_compile = _translate_slabs.__dict__.get('compile')
    _translate_slabs.compile = no_compile
    for wave in waves:
        wave.run()
        verifier.run(wave)
    torch.cuda.synchronize()
    assert torch.equal(logical(src, allocation_tensors(s), blocks).view(torch.int16),
                       logical(dst, allocation_tensors(d), blocks).view(torch.int16))
    _translate_slabs.compile = original_compile
"""
    env = {
        **os.environ,
        "TRITON_INTERPRET": "0",
        "TRITON_CACHE_DIR": str(tmp_path),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
    }
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@interpreted
def test_translate_from_keeper_relative_storage():
    keeper = torch.zeros(32768, dtype=torch.uint8)
    storage = torch.frombuffer(memoryview(keeper.numpy()), dtype=torch.bfloat16, offset=128, count=12288)
    view = storage.view(3, 16, 2, 128)
    view.fill_(1)
    src = KVLayout.from_views([view], "B N H C", allocations=[(keeper.data_ptr(), keeper.numel())])
    dst, db, new = make_pool("BNHC", l=1, b=3)
    translate(src, addresses([keeper]), dst, addresses(db), range(3), range(3))
    assert new[0].eq(1).all()
