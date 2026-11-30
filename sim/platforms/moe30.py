"""Qwen3-30B-A3B-FP8 on one GH200, vLLM 0.30/0.31.

Step time: the MoE reads each expert once per step (128 experts, 8 per token): 4.1 ms at 1 request, 6.3 ms at 4,
10.7 ms at 16. Whether decode steps pay for the padded CUDA graph differs by workload (ShareGPT and OpenR1 fit better
without, OpenSWE with), so the calibration picks it on its fitted runs."""

import json
from pathlib import Path

NAME = "Qwen3-30B-A3B-FP8, 1x GH200"
EXPERTS = [128, 8]
PAD = (False, True)

ROOT = Path(__file__).resolve().parents[2]


def kv_bytes_per_token(cfg: dict, log: str, tokens: int) -> int:
    """Standard attention, K and V in 16 bits, from the model's configuration."""
    c = json.loads((ROOT / cfg["engine_args"]["model"] / "config.json").read_text())
    return c["num_hidden_layers"] * c["num_key_value_heads"] * c["head_dim"] * 2 * 2
