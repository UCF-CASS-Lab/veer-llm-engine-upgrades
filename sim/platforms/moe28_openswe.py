"""Qwen3-30B-A3B-FP8 on one GH200, vLLM 0.28.0 -> 0.29.0 (the MoE final matrix), serving OpenSWE: its own
simulator version, calibrated and validated only on its own runs, so a change for one workload cannot move another's.

Step time: the MoE reads each expert once per step (128 experts, 8 per token); whether decode steps pay for the padded
CUDA graph is picked by the calibration on its fitted runs."""

from sim.platforms.moe30 import kv_bytes_per_token  # noqa: F401  standard attention, K and V in 16 bits

NAME = "Qwen3-30B-A3B-FP8, 1x GH200, vLLM 0.28 -> 0.29, OpenSWE"
EXPERTS = [128, 8]
PAD = (False, True)
# Requests per iteration: 128, the largest CUDA graph (measured on ShareGPT; OpenSWE's 32-agent runs never reach it).
MAX_SEQS = 128
# As moe28_openr1: a prefill's statistics arrive a step late, so steps are fitted in pairs (sim/perf.pairs).
PAIR_STEPS = True
# The switch hashes the moved requests' blocks into the new release's prefix cache (router_phases: injected
# hashed_blocks 3,227-27,913 at 30-80%), so the cache is kept.
SWITCH_KEEPS_CACHE = True
# Step and preparation noise: chosen on the 15 seed-0 runs, all six combinations replayed: neither 70/71, pooled median
# 2.5% (preparation noise only 69/71, 2.2%; step noise 60-62/71: TTFT 15% off).
STEP_NOISE = False  # True: every step; "prefill": steps with a prefill only
PREP_NOISE = False
