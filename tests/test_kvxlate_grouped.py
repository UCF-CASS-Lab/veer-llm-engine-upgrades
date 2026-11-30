"""KV translation of grouped, opaque KV pages (veer/kvxlate/grouped.py): DeepSeek V4, vLLM 0.28 -> 0.29."""

import json
import os
from pathlib import Path

import pytest
import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

interpreted = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason='kernels run on CPU tensors: CUDA_VISIBLE_DEVICES= python -m pytest tests -m "not gpu"',
)

from test_kvxlate_layout import addresses, random_bits
from veer.kvxlate import grouped
from veer.kvxlate.kernel import translate

DATA = Path(__file__).parent / "data/dsv4_kv_pages_0.28.0_0.29.0.json"


def descriptor(plan: dict) -> tuple[dict, list]:
    """A keeper KV descriptor and pool records for one release's page plan (one allocation)."""
    stride = next(iter(plan["pages"].values()))["block_stride"]
    pages = {n: {"alloc": 0, **p} for n, p in plan["pages"].items()}
    desc = {"num_blocks": plan["num_blocks"], "groups": plan["groups"], "pages": pages,
            "semantics": {"kv_dtypes": ["fp8_ds_mla"]}, "page_format": "deepseek_v4/fp8_ds_mla"}
    return desc, [(0, plan["num_blocks"] * stride)]


def test_dsv4_028_to_029_is_a_page_move():
    plans = json.loads(DATA.read_text())
    (old, old_rec), (new, new_rec) = descriptor(plans["0.28.0"]), descriptor(plans["0.29.0"])
    assert grouped.reasons(old, new, old_rec, new_rec) == []
    assert grouped.group_map(old, new) == [2, 0, 1, 3, 4]
    moved = sum(old["pages"][n]["offset"] != new["pages"][n]["offset"] for n in old["pages"])
    assert moved == 101
    pairs = grouped.pairs(old, old_rec, new, new_rec)  # every layout validates (bounds, disjoint pages)
    assert sorted(n for p in pairs for n in p.names) == sorted(old["pages"])
    assert {p.src.head_size * 2 for p in pairs} == {old["pages"][n]["page"] for n in old["pages"]}
    env = grouped.envelope(old, old_rec)
    assert env.head_size * 2 == old["pages"][next(iter(old["pages"]))]["block_stride"]


def small() -> tuple[tuple[dict, list], tuple[dict, list]]:
    """Two overlaid groups in 192-byte blocks. Group A's pages reorder (spec-grouped in the new release); group B's
    stay; the new release lists B first."""
    a = {"a0": 64, "a1": 32, "a2": 64}
    b = {"b0": 96, "b1": 64}

    def plan(order_a, groups):
        pages, off = {}, 0
        for n in order_a:
            pages[n] = {"offset": off, "block_stride": 192, "page": a[n]}
            off += a[n]
        off = 0
        for n in ("b0", "b1"):
            pages[n] = {"offset": off, "block_stride": 192, "page": b[n]}
            off += b[n]
        return {"num_blocks": 6, "groups": groups, "pages": pages}

    old = plan(["a0", "a1", "a2"], [["a0", "a1", "a2"], ["b0", "b1"]])
    new = plan(["a0", "a2", "a1"], [["b0", "b1"], ["a0", "a1", "a2"]])
    return descriptor(old), descriptor(new)


def run(old, old_rec, new, new_rec, records):
    """Copy every exported block with its owner group's layouts, as the pause does."""
    src = [torch.empty(old_rec[0][1], dtype=torch.uint8)]
    dst = [torch.full((new_rec[0][1],), 0xA5, dtype=torch.uint8)]
    random_bits(src)
    owners = grouped.owners(records, len(old["groups"]))
    for p in grouped.pairs(old, old_rec, new, new_rec):
        blocks = sorted(b for b, g in owners.items() if g == p.old_group)
        if blocks:
            translate(p.src, addresses(src), p.dst, addresses(dst), blocks, blocks)
    return src[0], dst[0], owners


@interpreted
def test_pages_move_with_their_owner_group():
    (old, old_rec), (new, new_rec) = small()
    assert grouped.reasons(old, new, old_rec, new_rec) == []
    records = [{"id": "r1", "blocks": [1, 4], "more": [[2]]}, {"id": "r2", "blocks": [], "more": [[5]]}]
    src, dst, owners = run(old, old_rec, new, new_rec, records)
    assert owners == {1: 0, 4: 0, 2: 1, 5: 1}
    expected = torch.full_like(dst, 0xA5)
    for block, g in owners.items():
        for n in old["groups"][g]:  # the owner's pages, nothing else
            o, q, size = old["pages"][n]["offset"], new["pages"][n]["offset"], old["pages"][n]["page"]
            expected[block * 192 + q: block * 192 + q + size] = src[block * 192 + o: block * 192 + o + size]
    assert torch.equal(dst, expected)
    moved = grouped.reorder(records, grouped.group_map(old, new))
    assert moved == [{"id": "r1", "blocks": [2], "more": [[1, 4]]}, {"id": "r2", "blocks": [5], "more": [[]]}]


def test_refusals_name_the_reason():
    (old, old_rec), (new, new_rec) = small()

    def changed(edit):
        d = json.loads(json.dumps(new))
        edit(d)
        return grouped.reasons(old, d, old_rec, new_rec)

    assert "page bytes differ" in changed(lambda d: d["pages"]["a1"].update(page=34))[0]
    assert "different layers" in changed(lambda d: d["groups"].__setitem__(0, ["b0"]))[0]
    assert "different layers" in changed(lambda d: d["groups"][1].remove("a2"))[0] or \
        "name different layers" in changed(lambda d: d["groups"][1].remove("a2"))[0]
    assert "overlaps itself" in changed(lambda d: d["pages"]["a2"].update(offset=40))[0]
    assert "KV dtypes differ" in changed(lambda d: d["semantics"].update(kv_dtypes=["auto"]))[0]
    assert "shrinks" in changed(lambda d: d.update(num_blocks=5))[0]
    assert "page format not verified" in changed(lambda d: d.pop("page_format"))[0]
    assert "page format not verified" in changed(lambda d: d.update(page_format="other"))[0]
    assert "no page groups" in grouped.reasons({"layers": []}, new, old_rec, new_rec)[0]
    with pytest.raises(ValueError, match="held by groups"):
        grouped.owners([{"id": "r", "blocks": [3], "more": [[3]]}], 2)
