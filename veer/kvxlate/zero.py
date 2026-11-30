"""Exact byte complements of a wave's writes (no tensor-element enumeration)."""

from .waves import _plane_ranges


def merge(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(hi, out[-1][1])
        else:
            out.append([lo, hi])
    return out


def write_pattern(layout):
    """Before freeze: collapse adjacent K/V and packed axes with the same B stride."""
    groups = {}
    for a, start, width, stride in _plane_ranges(layout, [1] * len(layout.allocation_bytes)):
        groups.setdefault((a, stride), []).append((start, start + width))
    return [(a, lo, hi, stride) for (a, stride), spans in groups.items() for lo, hi in merge(spans)]


def unwritten(pattern, sizes, chunks, blocks):
    """Yield (allocation, lo, hi) for created bytes not written by this wave."""
    created, writes = {}, {}
    for a, c in chunks:
        created.setdefault(a, []).append((c * sizes[a], (c + 1) * sizes[a]))
    for a, lo, hi, stride in pattern:
        if a in created:
            writes.setdefault(a, []).extend((lo + b * stride, hi + b * stride) for b in blocks)
    for a, spans in created.items():
        occupied = merge(writes.get(a, []))
        i = 0
        for lo, hi in merge(spans):
            while i < len(occupied) and occupied[i][1] <= lo:
                i += 1
            j, cursor = i, lo
            while j < len(occupied) and occupied[j][0] < hi:
                begin, end = occupied[j]
                if cursor < begin:
                    yield a, cursor, min(begin, hi)
                cursor = max(cursor, end)
                j += 1
            if cursor < hi:
                yield a, cursor, hi
