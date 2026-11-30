"""Qwen3-30B-A3B-FP8 at TP=4 with expert parallelism on 4x RTX PRO 4000 (PCIe), vLLM 0.30.0 -> 0.31.0 (the RTX
matrix), serving OpenSWE: its own simulator version, calibrated and validated only on its own runs.
Veer is the paced start-up (GPU turns): on this server it beats the unpaced one at every cell.

Step time: the MoE reads each expert once per step (128 experts, 8 per token); whether decode steps pay for the padded
CUDA graph is picked by the calibration on its fitted runs."""

from sim.platforms.moe30 import kv_bytes_per_token  # noqa: F401  standard attention, K and V in 16 bits

NAME = "Qwen3-30B-A3B-FP8, 4x RTX PRO 4000 (TP=4, EP=4), vLLM 0.30 -> 0.31, OpenSWE"
EXPERTS = [128, 8]
PAD = (False, True)
# Requests per iteration: vLLM's default for a 24 GB GPU (2,048 tokens per step, 256 requests).
MAX_SEQS = 256
PAIR_STEPS = True
# The switch hashes the moved requests' blocks into the new release's prefix cache (injected hashed_blocks > 0).
SWITCH_KEEPS_CACHE = True
STEP_NOISE = True  # as moe30tp4_sharegpt: not chosen on this workload's runs
PREP_NOISE = False
