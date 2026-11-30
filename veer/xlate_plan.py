"""Pure-Python translation geometry shared with the torch-free router."""

import json


def merge_waves(plan, src, ss, dst, ds, budget):
    """Greedily merge neighbours, charging all creates before any merged release."""
    from veer.kvxlate import Wave, WavePlan
    from veer.kvxlate.waves import _bytes
    waves = []
    blocks, creates, frees = [], [], []
    balance = peak = need = freed = 0

    def flush():
        nonlocal balance, peak, need, freed
        if blocks or creates or frees:
            waves.append(Wave(tuple(blocks), tuple(creates), tuple(frees)))
            peak = max(peak, balance + need)
            balance += need - freed
            blocks.clear(); creates.clear(); frees.clear()
            need = freed = 0

    for wave in plan.waves:
        cost = _bytes(dst, ds, wave.target_chunks)
        if balance + need + cost > budget:
            flush()
        if balance + need + cost > budget:
            raise ValueError(f"merged wave needs {balance + need + cost} extra bytes, budget is {budget}")
        blocks.extend(wave.block_ids)
        creates.extend(wave.target_chunks)
        frees.extend(wave.source_chunks)
        need += cost
        freed += _bytes(src, ss, wave.source_chunks)
    flush()
    return WavePlan(waves, peak)


def chunk_remap(src, ss, dst, ds):
    """Exact whole-layer allocations concatenated in one target allocation."""
    fields = ("num_layers", "num_blocks", "block_size", "num_kv_heads", "head_size", "format", "scales", "strides", "x")
    if any(getattr(src, f) != getattr(dst, f) for f in fields) or len(dst.allocation_bytes) != 1:
        return None
    layer_bytes = src.num_blocks * src.block_size * src.num_kv_heads * src.head_size * 2 * src.itemsize
    if len(src.allocation_bytes) != src.num_layers or dst.allocation_bytes != [layer_bytes * src.num_layers]:
        return None
    pairs, seen = [], set()
    for l in range(src.num_layers):
        a = src.alloc[l][0]
        if a in seen or src.alloc[l] != [a,a] or dst.alloc[l] != [0,0]:
            return None
        seen.add(a)
        if src.allocation_bytes[a] != layer_bytes or ss[a] != ds[0] or layer_bytes % ss[a]:
            return None
        if min(src.base[l]) != 0 or dst.base[l] != [v + l * layer_bytes for v in src.base[l]]:
            return None
        pairs.extend((a,c,0,l * layer_bytes // ss[a] + c) for c in range(layer_bytes // ss[a]))
    return pairs


def handoff_reasons(engine_args):
    events = engine_args.get("kv_events_config") or {}
    if isinstance(events, str):
        events = json.loads(events)
    return ["KV events enabled: synthetic adoption Request is unsupported"] if events.get("enable_kv_cache_events") else []
