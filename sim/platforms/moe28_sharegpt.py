"""Qwen3-30B-A3B-FP8 on one GH200, vLLM 0.28.0 -> 0.29.0 (the MoE final matrix), serving ShareGPT: its own
simulator version, calibrated and validated only on its own runs, so a change for one workload cannot move another's.

Step time: the MoE reads each expert once per step (128 experts, 8 per token); whether decode steps pay for the padded
CUDA graph is picked by the calibration on its fitted runs."""

from sim.platforms.moe30 import kv_bytes_per_token  # noqa: F401  standard attention, K and V in 16 bits

NAME = "Qwen3-30B-A3B-FP8, 1x GH200, vLLM 0.28 -> 0.29, ShareGPT"
EXPERTS = [128, 8]
PAD = (False, True)
# Requests per iteration: 128, the largest CUDA graph; the 150% no-upgrade runs hold exactly 128 with requests waiting.
MAX_SEQS = 128
# Fit on pairs of consecutive steps: a prefill's statistics arrive a step late and the next step's ~3 ms after
# them (sim/perf.pairs; ShareGPT >= 80% load: per-step p90 error 296% without).
PAIR_STEPS = True
# The switch hashes the moved requests' blocks into the new release's prefix cache (router_phases: injected
# hashed_blocks > 0 in every run), so the cache is kept; prefix hits are 0.6% (ShareGPT) and 0% (OpenR1) of prompt
# tokens anyway.
SWITCH_KEEPS_CACHE = True
# Step and preparation noise: chosen on the 15 seed-0 runs, all six combinations replayed: 70/75 method-metric medians within the thresholds with or without preparation noise, 62/75 without step noise
#.
STEP_NOISE = True  # True: every step; "prefill": steps with a prefill only
PREP_NOISE = False
