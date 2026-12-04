import pytest
import torch

from test_kvxlate_layout import FAMILIES, make_pool
from veer.kvxlate.waves import _plane_ranges, plan_waves
from veer.kvxlate.reference import offsets


def exact_chunks(layout, sizes, block):
    out = set()
    for l in range(layout.num_layers):
        for k in range(2):
            a = layout.alloc[l][k]
            index = offsets(layout, l, k, [block]).flatten() * layout.itemsize
            for byte in range(layout.itemsize):
                out.update((a, int(c)) for c in torch.unique((index + byte) // sizes[a]))
    return out


def block_chunks(layout, sizes, block):
    touched = set()
    for a, start, width, stride in _plane_ranges(layout, sizes):
        start += block * stride
        touched.update((a, c) for c in range(start // sizes[a], (start + width - 1) // sizes[a] + 1))
    return touched


def check_plan(src, ss, dst, ds, live, budget):
    plan = plan_waves(src, ss, dst, ds, live, budget)
    source = {b: exact_chunks(src, ss, b) for b in live}
    target = {b: exact_chunks(dst, ds, b) for b in live}
    moved, freed, created, order = set(), set(), set(), []
    balance, peak = 0, 0
    for wave in plan.waves:
        assert not moved.intersection(wave.block_ids)
        assert not created.intersection(wave.target_chunks)
        assert not freed.intersection(wave.source_chunks)
        cost = sum(min(ds[a], dst.allocation_bytes[a] - c * ds[a]) for a, c in wave.target_chunks)
        balance += cost
        peak = max(peak, balance)
        assert balance <= budget
        created.update(wave.target_chunks)
        for b in wave.block_ids:
            assert target[b] <= created
        moved.update(wave.block_ids)
        order.extend(wave.block_ids)
        for b in set(live) - moved:
            assert not source[b].intersection(wave.source_chunks)
        freed.update(wave.source_chunks)
        balance -= sum(min(ss[a], src.allocation_bytes[a] - c * ss[a]) for a, c in wave.source_chunks)
    assert moved == set(live) and order == sorted(live)
    assert created == {(a, c) for a, n in enumerate(dst.allocation_bytes) for c in range((n + ds[a] - 1) // ds[a])}
    assert freed == {(a, c) for a, n in enumerate(src.allocation_bytes) for c in range((n + ss[a] - 1) // ss[a])}
    assert peak == plan.peak_extra_bytes <= budget
    return plan


@pytest.mark.parametrize("source", FAMILIES)
@pytest.mark.parametrize("target", FAMILIES)
def test_wave_invariants_all_layout_pairs(source, target):
    src, _, _ = make_pool(source)
    dst, _, _ = make_pool(target)
    live = [0, 1, 3, 4, 7, 8, 11, 12, 16, 19]
    ss = [16384] * len(src.allocation_bytes)
    ds = [16384 if target == "V0" else 32768] * len(dst.allocation_bytes)
    check_plan(src, ss, dst, ds, live, sum(dst.allocation_bytes))


def test_aligned_budget_one_wave_and_refusal():
    src, _, _ = make_pool("BNHC")
    dst, _, _ = make_pool("BLNHC")
    ss, ds = [16384] * 3, [49152]
    plan = check_plan(src, ss, dst, ds, range(20), 49152)
    assert len(plan.waves) == 10 and plan.peak_extra_bytes == 49152
    with pytest.raises(ValueError, match="budget"):
        plan_waves(src, ss, dst, ds, range(20), 49151)


@pytest.mark.parametrize("source,target", (("float8_e4m3fn", "bfloat16"), ("bfloat16", "float8_e4m3fn")))
def test_dtype_change_plans_waves(source, target):
    src, _, _ = make_pool("BNHC", source)
    dst, _, _ = make_pool("BLNHC", target)
    check_plan(src, [8192] * 3, dst, [24576], range(20), sum(dst.allocation_bytes))


def test_split_elements_and_padding_chunks():
    src, _, _ = make_pool("BHNC", b=3, n=3, h=1, d=4, l=1)
    dst, _, _ = make_pool("BNHC", b=3, n=3, h=1, d=4, l=1)
    sizes = [3]
    for b in range(3):
        assert block_chunks(src, sizes, b) == exact_chunks(src, sizes, b)
    check_plan(src, sizes, dst, sizes, [0, 2], sum(dst.allocation_bytes))


def test_empty_live_set_and_invalid_chunks():
    src, _, _ = make_pool("KBNHD")
    dst, _, _ = make_pool("BLNHC")
    plan = check_plan(src, [16384] * 3, dst, [32768], [], 0)
    assert plan.peak_extra_bytes == 0
    for sizes in (0, -7, [16384]):
        with pytest.raises(ValueError):
            plan_waves(src, sizes, dst, 32768, [1], 999999)
    with pytest.raises(ValueError, match="outside"):
        plan_waves(src, 16384, dst, 32768, [20], 999999)


def test_source_chunk_last_use_does_not_merge_pool():
    src, _, _ = make_pool("LBNHC", l=2, b=5, n=1, h=1, d=1)
    dst, _, _ = make_pool("LBNHC", l=2, b=5, n=1, h=1, d=1)
    check_plan(src, [8], dst, [8], range(5), 24)


def test_freed_bytes_can_fund_a_larger_wave():
    src, _, _ = make_pool("BNHC", l=1, b=4, n=1, h=1, d=1)
    dst, _, _ = make_pool("BNHC", l=1, b=4, n=1, h=1, d=1)
    plan = check_plan(src, [4], dst, [16], [0], 4)
    assert any(sum(16 for _ in w.target_chunks) > 4 for w in plan.waves)


def test_unused_target_chunks_are_backed_and_budgeted():
    src, _, _ = make_pool("BNHC", l=1, b=2, n=1, h=1, d=1)
    dst, _, _ = make_pool("BNHC", l=1, b=4, n=1, h=1, d=1)
    plan = check_plan(src, [4], dst, [4], [0], 8)
    assert not plan.waves[-1].block_ids and plan.waves[-1].target_chunks
    with pytest.raises(ValueError, match="budget"):
        plan_waves(src, 4, dst, 4, [0], 7)


def test_partial_final_chunk_accounting():
    src, _, _ = make_pool("BNHC", l=1, b=3, n=1, h=1, d=1)
    dst, _, _ = make_pool("BNHC", l=1, b=3, n=1, h=1, d=1)
    check_plan(src, [5], dst, [7], [0, 2], 12)


@pytest.mark.parametrize("sn,dn", [(16, 32), (32, 16)])
def test_block_size_change_refused(sn, dn):
    src, _, _ = make_pool("BNHC", l=1, b=4, n=sn, h=1, d=1)
    dst, _, _ = make_pool("BNHC", l=1, b=4, n=dn, h=1, d=1)
    with pytest.raises(ValueError, match="block size"):
        plan_waves(src, 64, dst, 64, [0, 1], 512)


@pytest.mark.parametrize("h", [1, 8])
def test_planner_large_affine_pool_latency(h):
    import time
    from veer.kvxlate import KVLayout

    b, n, d, l = 30000, 16, 128, 48
    size = b * n * h * d * 2 * 2
    layout = KVLayout(
        l,
        b,
        n,
        h,
        d,
        "bfloat16",
        [size] * l,
        [[i, i] for i in range(l)],
        [[0, d * 2]] * l,
        [[[n * h * 2 * d, h * 2 * d, 2 * d, 1, 0]] * 2] * l,
        [[1, 1]] * l,
    )
    start = time.perf_counter()
    plan = plan_waves(layout, 2**21, layout, 2**21, range(b), 2**21 * l * 2)
    elapsed = time.perf_counter() - start
    assert sum(len(w.block_ids) for w in plan.waves) == b
    assert elapsed < 1.0, elapsed  # allow scheduling jitter on shared CPU runners


def test_affine_chunk_intervals_against_byte_enumeration():
    import random

    rng = random.Random(18)
    for _ in range(60):
        family = rng.choice(FAMILIES[:-1])
        layout, _, _ = make_pool(family, l=2, b=3, n=rng.randint(1, 4), h=rng.randint(1, 3), d=rng.randint(1, 5))
        sizes = [rng.randint(1, 2 * n) for n in layout.allocation_bytes]
        for b in range(3):
            assert block_chunks(layout, sizes, b) == exact_chunks(layout, sizes, b)
        live = rng.sample(range(3), rng.randint(0, 3))
        check_plan(layout, sizes, layout, sizes, live, sum(layout.allocation_bytes))
