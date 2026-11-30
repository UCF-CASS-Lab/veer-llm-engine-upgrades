"""CPU oracle/poison checks for the affine slab path."""

import itertools
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

interpreted = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason='kernels run on CPU tensors: CUDA_VISIBLE_DEVICES= python -m pytest tests -m "not gpu"',
)

from tests.test_kvxlate_layout import addresses, make_pool, random_bits
from veer.kvxlate.kernel import prepare_translation
from veer.kvxlate.reference import dequantize, logical, offsets, quantize, scatter_logical
from veer.vllm_adapter.verify import Verifier

ORDERS = ("LBNHC", "LBHNC", "LHBNC", "BLHNC", "BLNHC", "BHLNC")


def check_waves(src, sb, dst, db):
    saved = [t.clone() for t in sb]
    for t in db:
        t.fill_(0xA5)
    expected = [t.clone() for t in db]
    si, di = [4, 0, 2], [1, 3, 0]
    values = logical(src, sb, range(src.num_blocks))
    if src.format != dst.format or src.scales != dst.scales:
        values = quantize(dst, dequantize(src, values))
    dtype = torch.int16 if dst.itemsize == 2 else torch.uint8
    values = values.view(dtype)
    wanted = logical(dst, expected, range(dst.num_blocks)).view(dtype)
    shape = wanted.shape
    for l in (2, 0):
        wanted[l, :, di] = values[l, :, si]
    scatter_logical(dst, expected, range(dst.num_blocks), wanted.reshape(shape).view(getattr(torch, dst.dtype)))
    prepared = prepare_translation(src, addresses(sb), dst, addresses(db), si, di, layers=[2, 0])
    verifier = Verifier(prepared)
    verifier.warmup()
    for a, b in ((0, 1), (1, len(si)), (len(si), len(si))):
        wave = prepared.prepare_wave(a, b)
        wave.run()
        verifier.run(wave)
    assert all(torch.equal(a, b) for a, b in zip(expected, db))
    assert all(torch.equal(a, b) for a, b in zip(saved, sb))
    return dict(prepared._full._options)


@interpreted
@pytest.mark.parametrize("source,target", tuple(itertools.product(ORDERS, repeat=2)))
@pytest.mark.parametrize("h,d", tuple(itertools.product((1, 2), (64, 128))))
def test_six_orders_odd_slabs_and_partial_blocks(source, target, h, d):
    src, sb, _ = make_pool(source, b=5, n=5, h=h, d=d)
    dst, db, _ = make_pool(target, b=5, n=5, h=h, d=d)
    random_bits(sb)
    check_waves(src, sb, dst, db)


@interpreted
@pytest.mark.parametrize("fmt", ("float8_e4m3fn", "float8_e5m2"))
@pytest.mark.parametrize("h", (1, 2))
def test_fp8_with_equal_scales_is_a_raw_copy(fmt, h):
    scales = [[[1 + k + l + j / 3 for j in range(h)] for k in range(2)] for l in range(3)]
    src, sb, _ = make_pool("LBHNC", fmt, b=5, n=5, h=h, scales=scales)
    dst, db, _ = make_pool("BHLNC", fmt, b=5, n=5, h=h, scales=scales)
    random_bits(sb)
    assert check_waves(src, sb, dst, db)["SU"] == 1


@interpreted
@pytest.mark.parametrize("source,target", (("bfloat16", "float8_e4m3fn"), ("bfloat16", "float8_e5m2"),
                                           ("float8_e4m3fn", "bfloat16"), ("float8_e5m2", "bfloat16"),
                                           ("float8_e4m3fn", "float8_e4m3fn")))
@pytest.mark.parametrize("h,d", tuple(itertools.product((1, 2), (64, 128))))
@pytest.mark.parametrize("per_head", (False, True))
def test_scales_per_tensor_and_per_head_bit_exact(source, target, h, d, per_head):
    def scales(fmt, factor):
        if not fmt.startswith("float8"):
            return None
        return [[[factor * (1 + k + l + j / 3) for j in range(h)] if per_head else factor * (1 + k + l)
                 for k in range(2)] for l in range(3)]
    src, sb, _ = make_pool("LBHNC", source, b=5, n=5, h=h, d=d, scales=scales(source, .3))
    dst, db, _ = make_pool("BHLNC", target, b=5, n=5, h=h, d=d, scales=scales(target, 1.7))
    values = (torch.randn((3, 2, 5, 5, h, d), generator=torch.Generator().manual_seed(91)) * 2).to(getattr(torch, source))
    scatter_logical(src, sb, range(5), values)
    assert not check_waves(src, sb, dst, db)["RAW"]


@interpreted
def test_slab_verifier_detects_each_byte_and_multiple_head_tiles():
    src, sb, _ = make_pool("LBHNC", b=5, n=17, h=5)
    dst, db, _ = make_pool("BHLNC", b=5, n=17, h=5)
    random_bits(sb)
    si, di = [4, 0, 2], [1, 3, 0]
    prepared = prepare_translation(src, addresses(sb), dst, addresses(db), si, di, layers=[2, 0])
    assert prepared._full._grid[2] == 2 and dict(prepared._full._options)["BLOCK_MAJOR"]
    verifier = Verifier(prepared)
    verifier.warmup()
    for start, stop in ((0, 1), (1, len(si)), (len(si), len(si))):
        wave = prepared.prepare_wave(start, stop)
        wave.run()
        verifier.run(wave)
    wave = prepared.prepare_wave(1, len(si))
    element = offsets(dst, 0, 1, [di[-1]])[0, dst.block_size - 1, -1, -1].item() * dst.itemsize
    base = db[dst.alloc[0][1]]
    for offset in range(element, element + dst.itemsize):
        base[offset] ^= 1
        corrupted = base.clone()
        with pytest.raises(AssertionError, match="differs"):
            verifier.run(wave)
        assert torch.equal(base, corrupted)
        base[offset] ^= 1
        verifier.run(wave)
    verifier.run(prepared.prepare_wave(0, 1))


@interpreted
def test_cached_disjoint_proof_revalidates_mutated_descriptor():
    src, sb, _ = make_pool("BHLNC", b=5, n=5, h=2, d=64)
    dst, db, _ = make_pool("BLNHC", b=5, n=5, h=2, d=64)
    prepare_translation(src, addresses(sb), dst, addresses(db), [0], [1])
    src.base[1][0] = src.base[0][0]
    with pytest.raises(ValueError, match="overlapping"):
        prepare_translation(src, addresses(sb), dst, addresses(db), [0], [1])


def test_slab_sm120_codegen_without_gpu(tmp_path):
    code = r"""
import inspect
import torch
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDABackend
from triton.runtime.jit import create_function_from_signature
from veer.kvxlate.kernel import _translate_slabs
from veer.vllm_adapter.verify import _verify_slabs
sig = {s: '*i64' for s in ('SB','DB','SM','DM','SI','DI','Layers')}
sig.update(SS='*fp32', DS='*fp32', count='i64')
base = dict(SN=16, H=2, WIDTHS=(128,128), SST=((512,256),)*2, DST=((256,4096),)*2,
            SU=2, DU=2, SV=(8,8), DV=(8,8), SDT=0, DDT=0, RAW=True, RN=16, RH=2, BLOCK_MAJOR=True)
cases = [base, dict(base, H=1, RH=1, SST=((128,0),)*2, DST=((128,0),)*2, BLOCK_MAJOR=False),
         dict(base, SU=1, DU=1, SV=(16,16), DV=(16,16))]
for opts in cases:
    compiled = triton.compile(ASTSource(_translate_slabs, sig, opts), target=GPUTarget('cuda',120,32))
    ptx = compiled.asm['ptx']
    assert 'div.s64' not in ptx and 'rem.s64' not in ptx
    assert 'ld.global.v4.b32' in ptx and 'st.global.v4.b32' in ptx
    verified = triton.compile(ASTSource(_verify_slabs, dict(sig, Error='*i32'), opts),
                              target=GPUTarget('cuda',120,32))
    assert 'atom.global' in verified.asm['ptx'] or 'red.global' in verified.asm['ptx']
binder = create_function_from_signature(inspect.signature(_translate_slabs.fn), _translate_slabs.params, CUDABackend)
table = torch.empty(64, dtype=torch.int64)
keys = []
for count, offset in ((1,0), (16,1), (17,2), (2**31,3)):
    args = [table]*7 + [torch.empty(4)]*2
    args[4] = args[5] = table[offset:]
    keys.append(binder(*args, count, **base)[1])
assert all(k == keys[0] for k in keys)
"""
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "TRITON_INTERPRET": "0",
        "TRITON_CACHE_DIR": str(tmp_path),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
