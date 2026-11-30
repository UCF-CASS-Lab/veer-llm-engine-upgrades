"""Chunk ownership and memory accounting; pure Python, including layout imports."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import product


@dataclass
class Wave:
    block_ids: tuple
    target_chunks: tuple
    source_chunks: tuple


@dataclass
class WavePlan:
    waves: list
    peak_extra_bytes: int


def _sizes(layout, sizes):
    sizes = [sizes] * len(layout.allocation_bytes) if isinstance(sizes, int) else list(sizes)
    if len(sizes) != len(layout.allocation_bytes) or any(type(s) is not int or s <= 0 for s in sizes):
        raise ValueError("chunk sizes must be positive integers, one per allocation")
    return sizes


def _plane_ranges(layout, sizes):
    """Byte intervals with exactly the same chunk coverage as each affine plane."""
    for l, k in product(range(layout.num_layers), range(layout.num_components)):
        a = layout.alloc[l][k]
        axes = sorted((s * layout.itemsize, n) for s, n in layout.axes(l, k, blocks=False))
        width = layout.itemsize
        while axes and axes[0][0] - width < sizes[a]:
            stride, n = axes.pop(0)
            width += stride * (n - 1)
        for index in product(*(range(n) for _, n in axes)):
            start = layout.base[l][k] + sum(i * s for i, (s, _) in zip(index, axes))
            yield a, start, width, layout.strides[l][k][0] * layout.itemsize


def _chunk_uses(layout, sizes, blocks):
    """Yield chunk and [first,last] live-user indices by inverting affine ranges."""
    if not blocks:
        return
    for a, start, width, stride in _plane_ranges(layout, sizes):
        size = sizes[a]
        first_chunk = (start + blocks[0] * stride) // size
        last_chunk = (start + blocks[-1] * stride + width - 1) // size
        for c in range(first_chunk, last_chunk + 1):
            if stride:
                low = -((start + width - 1 - c * size) // stride)
                high = ((c + 1) * size - 1 - start) // stride
                lo, hi = bisect_left(blocks, low), bisect_right(blocks, high)
            else:
                lo, hi = 0, len(blocks)
            if lo < hi:
                yield (a, c), lo, hi - 1


def _chunks(layout, sizes):
    return {(a, c) for a, n in enumerate(layout.allocation_bytes) for c in range((n + sizes[a] - 1) // sizes[a])}


def _bytes(layout, sizes, chunks):
    return sum(min(sizes[a], layout.allocation_bytes[a] - c * sizes[a]) for a, c in chunks)


def _retain_extents(src, ss, last, source_extents):
    seen = set()
    for a, start, count in source_extents:
        group = {(a, c) for c in range(start, start + count)}
        assert count > 0 and group <= _chunks(src, ss) and not group & seen, "invalid source extent"
        seen |= group
        end = max((last[c] for c in group if c in last), default=None)
        if end is not None:
            last.update({c: end for c in group})


def plan_waves(src, src_chunk_bytes, dst, dst_chunk_bytes, live_blocks, budget_bytes, *, source_extents=()):
    """Plan ascending source-block moves, retaining chunks until their last use."""
    if (src.num_layers, src.num_kv_heads, src.head_size) != (dst.num_layers, dst.num_kv_heads, dst.head_size):
        raise ValueError("wave planner requires equal layer/head geometry")
    if src.block_size != dst.block_size:
        raise ValueError("KV block size differs")
    if type(budget_bytes) is not int or budget_bytes < 0:
        raise ValueError("budget must be a nonnegative integer")
    ss, ds = _sizes(src, src_chunk_bytes), _sizes(dst, dst_chunk_bytes)
    blocks = sorted(set(live_blocks))
    if any(type(b) is not int or not 0 <= b < min(src.num_blocks, dst.num_blocks) for b in blocks):
        raise ValueError("live block outside layout bounds")
    last, first = {}, {}
    for chunk, _, hi in _chunk_uses(src, ss, blocks):
        last[chunk] = max(last.get(chunk, -1), hi)
    for chunk, lo, _ in _chunk_uses(dst, ds, blocks):
        first[chunk] = min(first.get(chunk, lo), lo)
    _retain_extents(src, ss, last, source_extents)
    dead = _chunks(src, ss) - last.keys()
    waves = [Wave((), (), tuple(sorted(dead)))] if dead else []
    balance = -_bytes(src, ss, dead)
    peak = 0
    creates, frees = {}, {}
    for chunk, i in first.items():
        creates.setdefault(i, []).append(chunk)
    for chunk, i in last.items():
        frees.setdefault(i, []).append(chunk)
    ends = sorted(set(frees) | {i - 1 for i in creates if i} | ({len(blocks) - 1} if blocks else set()))
    begin = 0

    def append(ids, need, free):
        nonlocal balance, peak
        balance += _bytes(dst, ds, need)
        if balance > budget_bytes:
            raise ValueError(f"wave needs {balance} extra bytes, budget is {budget_bytes}")
        peak = max(peak, balance)
        balance -= _bytes(src, ss, free)
        waves.append(Wave(tuple(ids), tuple(sorted(need)), tuple(sorted(free))))

    for end in ends:
        append(blocks[begin:end + 1], creates.get(begin, ()), frees.get(end, ()))
        begin = end + 1
    remaining = _chunks(dst, ds) - first.keys()
    if remaining:
        append((), remaining, ())
    return WavePlan(waves, peak)
