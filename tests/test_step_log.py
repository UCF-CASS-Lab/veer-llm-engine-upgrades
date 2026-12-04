"""The driver's per-step log, fed with vLLM's own stats objects (CPU only; run in a release env):

    .venvs/vllm-<ver>/bin/python -m pytest tests/test_step_log.py
"""

import json

import pytest

pytest.importorskip("vllm")
from vllm.v1.metrics.stats import IterationStats, SchedulerStats  # noqa: E402

from veer.driver import step_logger  # noqa: E402


def test_one_line_per_step(tmp_path):
    from vllm.v1.metrics import stats as stats_module
    if not hasattr(stats_module, "SchedulerIterationDetails"):
        pytest.skip("installed vLLM does not expose per-step scheduler details")
    path = tmp_path / "steps.jsonl"
    log = step_logger(str(path))(None, 0)
    stats = SchedulerStats(num_running_reqs=3, num_waiting_reqs=1, kv_cache_usage=0.25)
    stats.iteration_details = stats_module.SchedulerIterationDetails(
        iteration_index=7, num_ctx_requests=1, num_ctx_tokens=512, num_generation_requests=2,
        num_generation_tokens=2, elapsed_ms=12.3456)
    stats.prefix_cache_stats.queries, stats.prefix_cache_stats.hits = 512, 256
    log.record(stats, IterationStats(), engine_idx=2)
    log.record(SchedulerStats(), None)  # no iteration details (flag off): nothing written
    log.record(None, IterationStats())
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1
    r = rows[0]
    assert (r["e"], r["i"], r["ms"], r["ctx_tok"], r["gen_reqs"], r["running"], r["waiting"]) == (2, 7, 12.346, 512, 2, 3, 1)
    assert (r["kv"], r["pc_queries"], r["pc_hits"], r["preempted"], r["dummy"]) == (0.25, 512, 256, 0, False)
