"""KV translation for models whose KV cache has several overlaid groups of opaque pages (DeepSeek V4).

vLLM keeps such a cache in one allocation of `num_blocks` blocks of `block_stride` bytes. Every layer has one page per
block at `offset + b * block_stride`; the layers of one group tile a block, and the groups overlay each other (a block
id belongs to one group at a time). Between releases the bytes of a page may stay the same while the pages move inside
the block (vLLM 0.28 orders a group's pages by layer, 0.29 by spec), and the groups may be listed in another order.

Such a change is a pure page move. It is translated with the ordinary copy kernel: per (old group, new group, page
size), a source and a target `KVLayout` that describe each page as one opaque byte row (block size 1, one head, the
page split into two halves), copied raw. A live block is copied only with its owner group's layouts, so overlaid pages
of other groups are never written. Wave planning, chunk accounting and zeroing use the `envelope`: each block as one
span of `block_stride` bytes, which holds every group's pages in both releases.

Descriptor fields (worker.initialize_from_config): `groups` (layer names per KV cache group, in the release's order),
`pages` (per layer name: allocation index, byte offset of its block-0 page, block stride and page bytes) and
`page_format` (the shim's name for a page format verified to mean the same in every release that reports it; moving
pages is refused without one).
"""

from collections import defaultdict
from dataclasses import dataclass

from .layout import KVLayout

RAW = "float8_e4m3fn"  # uint8 storage needs an fp8 label; source and target share it, so the kernel copies raw bits


@dataclass(frozen=True)
class Pair:
    """Pages of one size in one group: copied from `src` (old release) to `dst` (new release) for that group's blocks."""
    old_group: int
    new_group: int
    names: tuple
    src: KVLayout
    dst: KVLayout


def is_grouped(desc: dict) -> bool:
    return bool(desc.get("groups")) and bool(desc.get("pages"))


def _pages(desc: dict) -> dict:
    pages = desc["pages"]
    names = [n for g in desc["groups"] for n in g]
    if sorted(names) != sorted(pages) or len(set(names)) != len(names):
        raise ValueError("KV groups and pages name different layers")
    for n, p in pages.items():
        if any(type(p.get(k)) is not int or p[k] < 0 for k in ("alloc", "offset", "block_stride", "page")) or \
                p["page"] <= 0 or p["page"] % 2:
            raise ValueError(f"invalid KV page entry for {n}: {p}")
    return pages


def reasons(old: dict, new: dict, old_records: list, new_records: list) -> list[str]:
    """Why a grouped KV change cannot be translated by moving pages (empty = it can)."""
    try:
        for d, which in ((old, "old"), (new, "new")):
            if not is_grouped(d):
                return [f"{which} KV descriptor has no page groups"]
        if not old.get("page_format") or old.get("page_format") != new.get("page_format"):
            return [f"KV page format not verified for moving pages: {old.get('page_format')} vs {new.get('page_format')}"]
        a, b = _pages(old), _pages(new)
        if set(map(frozenset, old["groups"])) != set(map(frozenset, new["groups"])):
            return ["KV cache groups have different layers"]
        if old["semantics"].get("kv_dtypes") != new["semantics"].get("kv_dtypes"):
            return [f"KV dtypes differ: {old['semantics'].get('kv_dtypes')} vs {new['semantics'].get('kv_dtypes')}"]
        if new["num_blocks"] < old["num_blocks"]:
            return [f"KV num_blocks shrinks ({old['num_blocks']} vs {new['num_blocks']})"]
        out = []
        for d, pages, recs, which in ((old, a, old_records, "old"), (new, b, new_records, "new")):
            allocs = {p["alloc"] for p in pages.values()}
            strides = {p["block_stride"] for p in pages.values()}
            if len(allocs) != 1 or len(strides) != 1:
                out.append(f"{which} KV pages span {len(allocs)} allocations and {len(strides)} block strides")
                continue
            size = {r[0]: r[1] for r in recs}.get(next(iter(allocs)))
            stride = next(iter(strides))
            origin = min(p["offset"] for p in pages.values())
            if size is None or origin + d["num_blocks"] * stride > size:
                out.append(f"{which} KV pages lie outside their allocation")
            for g in d["groups"]:  # a group's pages tile one block without overlapping
                spans = sorted((pages[n]["offset"] - origin, pages[n]["offset"] - origin + pages[n]["page"]) for n in g)
                if spans[-1][1] > stride or any(x[1] > y[0] for x, y in zip(spans, spans[1:])):
                    out.append(f"{which} KV group of {len(g)} layers overlaps itself or leaves its block")
        if out:
            return out
        if {p["block_stride"] for p in a.values()} != {p["block_stride"] for p in b.values()}:
            return ["KV block stride differs"]
        sizes = [n for n in a if a[n]["page"] != b[n]["page"]]
        if sizes:
            return [f"KV page bytes differ for {len(sizes)} layers, e.g. {sizes[0]}: {a[sizes[0]]['page']} vs {b[sizes[0]]['page']}"]
        return []
    except (ValueError, KeyError, TypeError) as e:
        return [str(e)]


def group_map(old: dict, new: dict) -> list[int]:
    """New group index of each old group (groups are matched by their layers)."""
    new_index = {frozenset(g): j for j, g in enumerate(new["groups"])}
    return [new_index[frozenset(g)] for g in old["groups"]]


def _allocation(desc: dict, records: list) -> tuple[int, int, int]:
    """(allocation bytes, block stride, byte offset of block 0) of the single KV allocation."""
    pages = desc["pages"]
    alloc = {p["alloc"] for p in pages.values()}.pop()
    size = {r[0]: r[1] for r in records}[alloc]
    return size, next(iter(pages.values()))["block_stride"], min(p["offset"] for p in pages.values())


def _rows(desc: dict, records: list, names: list[str], page: int) -> KVLayout:
    """Pages of one size as raw byte rows: one layer per page, block size 1, one head, two halves."""
    size, stride, _ = _allocation(desc, records)
    half = page // 2
    base = [[desc["pages"][n]["offset"], desc["pages"][n]["offset"] + half] for n in names]
    row = [stride, 0, 0, 1, 0]
    return KVLayout(len(names), desc["num_blocks"], 1, 1, half, "uint8", [size], [[0, 0] for _ in names], base,
                    [[row, row] for _ in names], [[1, 1] for _ in names], fp8_format=RAW)


def envelope(desc: dict, records: list) -> KVLayout:
    """Each block as one span of `block_stride` bytes: planning, chunk accounting and zeroing for every group."""
    size, stride, origin = _allocation(desc, records)
    row = [stride, 0, 0, 1, 0]
    return KVLayout(1, desc["num_blocks"], 1, 1, stride // 2, "uint8", [size], [[0, 0]],
                    [[origin, origin + stride // 2]], [[row, row]], [[1, 1]], fp8_format=RAW)


def pairs(old: dict, old_records: list, new: dict, new_records: list) -> list[Pair]:
    """Per (old group, new group, page size): the source and target layouts of that group's pages."""
    mapping = group_map(old, new)
    out = []
    for i, g in enumerate(old["groups"]):
        by_size = defaultdict(list)
        for n in g:
            by_size[old["pages"][n]["page"]].append(n)
        for page, names in sorted(by_size.items()):
            out.append(Pair(i, mapping[i], tuple(names), _rows(old, old_records, names, page),
                            _rows(new, new_records, names, page)))
    return out


def owners(records: list[dict], groups: int) -> dict[int, int]:
    """Old group of every block the exported requests hold ("blocks" is group 0, "more" the others)."""
    out = {}
    for x in records:
        tables = (x["blocks"], *x["more"])
        if len(tables) != groups:
            raise ValueError(f"request {x['id']} has {len(tables)} block tables, the cache has {groups} groups")
        for g, blocks in enumerate(tables):
            for b in blocks:
                if out.setdefault(b, g) != g:
                    raise ValueError(f"block {b} is held by groups {out[b]} and {g}")
    return out


def reorder(records: list[dict], mapping: list[int]) -> list[dict]:
    """Exported requests with their block tables in the new release's group order."""
    out = []
    for x in records:
        tables = [None] * len(mapping)
        for i, blocks in enumerate((x["blocks"], *x["more"])):
            tables[mapping[i]] = list(blocks)
        out.append({**x, "blocks": tables[0], "more": tables[1:]})
    return out
