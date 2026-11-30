"""Weight-table compatibility, no GPU needed: the decision the attach loader and the preflight
share. Run in any release env: .venvs/vllm-<ver>/bin/python -m pytest tests/test_compat.py"""

import torch
from torch import nn

from veer.vllm_adapter.kv import weight_mismatches


def entry(shape, dtype="bfloat16", kind="param"):
    return {"shape": list(shape), "dtype": dtype, "kind": kind, "id": 1, "size": 1 << 21, "alloc": 0,
            "offset": 0, "stride": [1] * len(shape)}


def model() -> nn.Module:
    with torch.device("meta"):
        m = nn.Sequential(nn.Linear(4, 8, bias=False, dtype=torch.bfloat16))
    m[0].scale_cpu = torch.empty(1, device="meta")  # like vLLM 0.30's attention `_k_scale_cpu`
    return m


def test_matching_table_has_no_mismatch():
    assert weight_mismatches(model(), {"0.weight": entry((8, 4)), "0.scale_cpu": entry((1,), "float32", "attr")}) == []


def test_tensor_missing_from_table():
    bad = weight_mismatches(model(), {"0.weight": entry((8, 4))})
    assert bad == ["0.scale_cpu: not in the weight table"]


def test_shape_and_dtype_differences():
    table = {"0.weight": entry((4, 8)), "0.scale_cpu": entry((1,), "bfloat16", "attr")}
    assert [b.split(":")[0] for b in weight_mismatches(model(), table)] == ["0.weight", "0.scale_cpu"]


def test_table_entry_without_module():
    table = {"0.weight": entry((8, 4)), "0.scale_cpu": entry((1,), "float32", "attr"), "1.weight": entry((2,))}
    assert weight_mismatches(model(), table) == ["1.weight: no module '1'"]
