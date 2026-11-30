"""CPU-only fixtures and independent checks of the release-label model."""

import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from veer.kvxlate import KVLayout, allocation_tensors
from veer.kvxlate.reference import logical, scatter_logical

torch.set_num_threads(1)
FAMILIES = ("KBNHD", "BKNHD", "BNHC", "LBNHC", "BLNHC", "BHNC", "V0")


def make_pool(family, dtype="bfloat16", *, n=16, h=2, d=64, b=20, l=3, scales=None, fp8_format=None):
    dt = getattr(torch, dtype)
    if family == "V0":
        x = 16 // torch.empty((), dtype=dt).element_size()
        tensors = [(torch.empty((b, h, d // x, n, x), dtype=dt), torch.empty((b, h, d, n), dtype=dt)) for _ in range(l)]
        labels = ("B H D/x N x", "B H D N")
    else:
        sizes = dict(L=l, K=2, B=b, N=n, H=h, D=d, C=2 * d)
        shape = [sizes[dim] for dim in family]
        tensors = torch.empty(shape, dtype=dt) if "L" in family else [torch.empty(shape, dtype=dt) for _ in range(l)]
        labels = " ".join(family)
    layout = KVLayout.from_views(tensors, labels, scales=scales, fp8_format=fp8_format, axis_order_verified=True)
    return layout, allocation_tensors(tensors), tensors


def addresses(bases):
    return torch.tensor([t.data_ptr() for t in bases], dtype=torch.int64)


def random_bits(bases, seed=17):
    g = torch.Generator().manual_seed(seed)
    for t in bases:
        t.copy_(torch.randint(0, 256, t.shape, dtype=torch.uint8, generator=g))


def bits(t):
    return t.contiguous().view(torch.uint8)


def native_logical(family, tensors, head_size):
    """Read physical tensor axes directly, without consulting KVLayout."""
    if family == "V0":
        return torch.stack(
            [
                torch.stack(
                    (
                        k.permute(0, 3, 1, 2, 4).reshape(k.shape[0], k.shape[3], k.shape[1], head_size),
                        v.permute(0, 3, 1, 2),
                    )
                )
                for k, v in tensors
            ]
        )
    if family == "LBNHC":
        t = tensors
    elif family == "BLNHC":
        t = tensors.permute(1, 0, 2, 3, 4)
    elif family == "BHNC":
        t = torch.stack(tensors).permute(0, 1, 3, 2, 4)
    elif family == "BNHC":
        t = torch.stack(tensors)
    elif family == "KBNHD":
        return torch.stack(tensors)
    else:
        return torch.stack(tensors).permute(0, 2, 1, 3, 4, 5)
    return t.reshape(*t.shape[:-1], 2, head_size).permute(0, 4, 1, 2, 3, 5)


@pytest.mark.parametrize("family", FAMILIES)
def test_layout_native_oracle_and_json(family):
    layout, bases, tensors = make_pool(family)
    random_bits(bases)
    restored = KVLayout.from_dict(json.loads(json.dumps(layout.to_dict())))
    assert restored == layout
    assert torch.equal(bits(logical(restored, bases, range(20))), bits(native_logical(family, tensors, 64)))
    values = logical(layout, bases, [3, 7, 11]).clone()
    scatter_logical(layout, bases, [0, 1, 2], values)
    assert torch.equal(bits(logical(layout, bases, [0, 1, 2])), bits(values))


@pytest.mark.parametrize("family", ("LBNHC", "BLNHC"))
def test_noncontiguous_layer_views_and_storage_offsets(family):
    _, _, tensor = make_pool(family)
    parent = torch.empty(tensor.numel() + 38, dtype=tensor.dtype)
    tensor = parent[19:-19].view(tensor.shape)
    views = list(tensor.unbind(0 if family == "LBNHC" else 1))
    layout = KVLayout.from_views(views, "B N H C")
    bases = allocation_tensors(views)
    assert len(bases) == 1 and layout.base[0][0] == 38
    random_bits(bases)
    assert torch.equal(bits(logical(layout, bases, range(20))), bits(native_logical(family, tensor, 64)))


@pytest.mark.parametrize("fault", ("stride", "plane", "bounds", "x", "scale", "format"))
def test_invalid_layouts_refused(fault):
    layout, _, _ = make_pool("BLNHC")
    data = layout.to_dict()
    if fault == "stride":
        data["strides"][0][0][2] = 1
    elif fault == "plane":
        data["base"][0][1] = data["base"][0][0]
    elif fault == "bounds":
        data["allocation_bytes"][0] -= 2
    elif fault == "x":
        data["x"][0][0] = 3
    elif fault == "scale":
        data["scales"] = [[1, 0]] * 3
    else:
        data["dtype"] = "uint8"
    with pytest.raises(ValueError):
        KVLayout.from_dict(data)


@pytest.mark.parametrize("label", ("B Q H C", "B N H D", "B B H C", "B N H D/x", "B N H K"))
def test_invalid_labels_refused(label):
    with pytest.raises(ValueError):
        KVLayout.from_views([torch.empty(20, 16, 2, 128)], label)


def test_engine_scale_tensors_become_json_float32_values():
    layout, _, _ = make_pool("BNHC", "float8_e4m3fn", scales=torch.tensor([[0.3, 0.7]] * 3))
    assert json.loads(json.dumps(layout.to_dict()))["scales"] == torch.tensor([[0.3, 0.7]] * 3).tolist()
    layout, _, _ = make_pool(
        "BNHC", "uint8", fp8_format="float8_e5m2", scales=[[torch.tensor([0.3, 0.7]), torch.tensor(0.5)]] * 3
    )
    assert layout.scales[0] == [torch.tensor([0.3, 0.7]).tolist(), 0.5]


def test_vendored_package_and_planner_need_no_torch():
    root = Path(__file__).resolve().parents[1] / "veer"
    code = "import sys; sys.path.insert(0, sys.argv[1]); import kvxlate; assert 'torch' not in sys.modules"
    subprocess.run(
        [sys.executable, "-S", "-c", code, str(root)], check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    )


def test_keeper_allocations_include_storage_prefix_rounding_and_regrouping():
    keeper = torch.zeros(32768, dtype=torch.uint8)
    buffer = memoryview(keeper.numpy())
    a = torch.frombuffer(buffer, dtype=torch.bfloat16, offset=128, count=6144)
    b = torch.frombuffer(buffer, dtype=torch.bfloat16, offset=16384, count=6144)
    views = [a[16 : 16 + 4096].view(2, 16, 2, 64), b[:4096].view(2, 16, 2, 64)]
    layout = KVLayout.from_views(views, "B N H C", allocations=[(keeper.data_ptr(), keeper.numel())])
    assert layout.allocation_bytes == [32768]
    assert layout.alloc == [[0, 0], [0, 0]]
    assert layout.base == [[160, 224], [16384, 16448]]
    views[0].fill_(1)
    views[1].fill_(2)
    assert logical(layout, [keeper], [0, 1])[0].eq(1).all()
    assert logical(layout, [keeper], [0, 1])[1].eq(2).all()
    from veer.kvxlate import plan_waves

    plan_waves(layout, 16384, layout, 16384, [0, 1], 32768)
    with pytest.raises(ValueError, match="allocation"):
        KVLayout.from_views(views, "B N H C", allocations=[(keeper.data_ptr(), 8192)])


def test_ambiguous_two_axes_require_verified_order():
    tensor = torch.empty(5, 2, 16, 2, 64, dtype=torch.bfloat16)
    for label in ("B K N H D", "B H N K D"):
        with pytest.raises(ValueError, match="ambiguous"):
            KVLayout.from_views([tensor], label)
    layout = KVLayout.from_views([tensor], "B K N H D", axis_order_verified=True)
    assert layout.num_kv_heads == 2


FORMULA_LABELS = {
    "F_HND": "K B H N D",
    "P_HND": "B K H N D",
    "Flex": "B N K H D",
    "old_FA_NHD": "B L K N H D",
    "old_FA_HND": "B H L K N D",
    "old_FI_HND": "B K H L N D",
    "old_C_NHD": "B L N H C",
    "old_C_HND": "B H L N C",
}


def formula_offset(family, l, k, b, t, h, d, B, T, H, D, L):
    if family == "F_HND":
        return (((k * B + b) * H + h) * T + t) * D + d
    if family == "P_HND":
        return (((b * 2 + k) * H + h) * T + t) * D + d
    if family == "Flex":
        return (((b * T + t) * 2 + k) * H + h) * D + d
    if family == "old_FA_NHD":
        return ((((b * L + l) * 2 + k) * T + t) * H + h) * D + d
    if family == "old_FA_HND":
        return ((((b * H + h) * L + l) * 2 + k) * T + t) * D + d
    if family == "old_FI_HND":
        return ((((b * 2 + k) * H + h) * L + l) * T + t) * D + d
    if family == "old_C_NHD":
        return (((b * L + l) * T + t) * H + h) * (2 * D) + k * D + d
    if family == "old_C_HND":
        return (((b * H + h) * L + l) * T + t) * (2 * D) + k * D + d
    if family == "V0_shared":
        x = 8
        if k == 0:
            return (((b * H + h) * (D // x) + d // x) * T + t) * x + d % x
        return B * T * H * D + (((b * H + h) * D + d) * T + t)
    raise AssertionError(family)


def formula_pool(family):
    B, T, H, D, L = 3, 5, 2, 16, 2
    if family == "V0_shared":
        raw = [torch.empty(2 * B * T * H * D, dtype=torch.bfloat16) for _ in range(L)]
        views = [(r[: B * T * H * D].view(B, H, D // 8, T, 8), r[B * T * H * D :].view(B, H, D, T)) for r in raw]
        label = ("B H D/x N x", "B H D N")
    else:
        label = FORMULA_LABELS[family]
        sizes = dict(B=B, N=T, H=H, D=D, K=2, L=L, C=2 * D)
        shape = [sizes[s] for s in label.split()]
        views = (
            torch.empty(shape, dtype=torch.bfloat16)
            if "L" in label
            else [torch.empty(shape, dtype=torch.bfloat16) for _ in range(L)]
        )
    return KVLayout.from_views(views, label, axis_order_verified=True), allocation_tensors(views)


def assert_formula_offsets(layout, family):
    from itertools import product
    from veer.kvxlate.reference import offsets

    B, T, H, D, L = 3, 5, 2, 16, 2
    for l, k in product(range(L), range(2)):
        expected = torch.tensor(
            [
                formula_offset(family, l, k, b, t, h, d, B, T, H, D, L)
                for b, t, h, d in product(range(B), range(T), range(H), range(D))
            ]
        )
        assert torch.equal(offsets(layout, l, k, range(B)).flatten(), expected)
        assert layout.alloc[l][k] == (0 if family.startswith("old_") else l)


@pytest.mark.parametrize("family", [*FORMULA_LABELS, "V0_shared"])
def test_first_principles_offsets_missing_native_families(family):
    layout, _ = formula_pool(family)
    assert_formula_offsets(layout, family)


@pytest.mark.parametrize("fault", ["kv_swap", "layer_permutation", "equal_shape_axis_swap"])
def test_first_principles_detects_semantic_descriptor_faults(fault):
    layout, _ = formula_pool("old_FA_HND")
    data = layout.to_dict()
    if fault == "equal_shape_axis_swap":
        wrong, _ = formula_pool("old_FI_HND")
    else:
        for table in ("alloc", "base", "strides", "x"):
            data[table] = [row[::-1] for row in data[table]] if fault == "kv_swap" else data[table][::-1]
        wrong = KVLayout.from_dict(data)
    assert (wrong.num_layers, wrong.num_blocks, wrong.num_kv_heads) == (2, 3, 2)
    with pytest.raises(AssertionError):
        assert_formula_offsets(wrong, "old_FA_HND")
