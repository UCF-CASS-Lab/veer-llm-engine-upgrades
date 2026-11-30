"""DeepSeek-V4-Flash on four GH200 (TP=4, EP=4), vLLM 0.30/0.31, serving OpenSWE: its own simulator version, calibrated
and validated only on the OpenSWE runs, so a change for one workload cannot move another's results.

Step time: decode steps run as CUDA graphs padded to the next capture size (1, 2, 4, 8, 16, ...: ~9.5 ms with 5 to 8
requests, ~11.6 ms with 9 to 15), and the MoE reads each expert once per step (256 routed experts, 6 per token)."""

import re

NAME = "DeepSeek-V4-Flash, 4x GH200, OpenSWE"
EXPERTS = [256, 6]
PAD = (True,)
# Requests per iteration: the engine's limit, 128 (the largest CUDA graph); the ShareGPT backlog after an outage holds
# it exactly with requests waiting. OpenR1 and OpenSWE never reach it, so it cannot be measured from their own runs.
MAX_SEQS = 128
# vLLM reuses no KV block holding generated tokens for this model: an agent's next call recomputes the previous
# answer and the previous prompt's last partial block. OpenSWE steady_1 recomputed 388,425 prompt tokens; reusing
# prompt blocks only predicts 387,657, reusing output blocks too 283,465. Only sessions (OpenSWE)
# send a previous output again.
CACHE_OUTPUTS = False
# Veer's switch injects the running requests' KV as their private blocks (router_phases: injected, hashed_blocks
# 0); the new release's prefix cache starts empty. OpenSWE unpaced: every moved agent's first call
# on the new release had 0 prefix-cache hits (12-34K tokens recomputed), later calls hit as before; hits 95-97%
# before the trigger, 64-75% in the 20 s after the switch.
SWITCH_KEEPS_CACHE = False
# Step times scatter around the model (a heavy step 176-308 ms against ~200 predicted; the old release between GPU
# turns). The calibration measures both distributions on the fitted runs; whether this version samples them
# (STEP_NOISE: steps without an upgrade, PREP_NOISE: the old release during preparation) is chosen by the error on
# the fitted runs (seed 0), never on the held-out ones.
# The 15 seed-0 runs (unpaced Veer, drain, restart, KV checkpointing, no upgrade): "prefill" 65/71
# method-metric medians within the thresholds, False 62/71
# The 15 seed-0 dsv4r runs: True/True 65/71, pooled median 3.2% (the earlier
# "prefill"/True 65/71, 4.2%)
STEP_NOISE = True  # True: every step; "prefill": steps with a prefill only
PREP_NOISE = True


def kv_bytes_per_token(cfg: dict, log: str, tokens: int) -> int:
    """One copy of the KV cache: compressed attention with one KV head, so under tensor parallelism every GPU holds
    all of it; KV migration sends one copy. One GPU's KV memory over the pool's tokens."""
    gib = float(re.search(r"Available KV cache memory: ([\d.]+) GiB", log).group(1))
    return round(gib * 2**30 / tokens)
