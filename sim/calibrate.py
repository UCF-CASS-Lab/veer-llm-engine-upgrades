"""The simulator's calibration for one platform (README.md), from its single-instance runs:

    python -m sim.calibrate <platform> results/<run> ...   ->   results/<date>_sim-calibration-<platform>/calibration.json

- the engine: KV pool and token budget per iteration (its log), requests per iteration (vLLM's default for that
  budget), KV bytes per token (the model's configuration);
- the step-time model, fitted on the no-upgrade runs of seed 0, its error measured on those of seeds 1 and 2;
- each method's upgrade costs by load, from its seed-0 runs (median over runs of a load). Runs of seeds 1 and 2 are
  held out for validation and never enter the costs."""

import argparse
import datetime
import json
import re
from pathlib import Path

import numpy as np
import yaml

from sim import perf, platforms

ROOT = Path(__file__).resolve().parents[1]


def max_seqs(runs: list[Path]) -> int:
    """Requests per iteration, measured: the most requests running in any step that left requests waiting (the
    engine was at its limit). On both GH200 platforms 128, the largest CUDA graph, not the 256 the vLLM 0.30 default
    for a 2,048-token budget would give: with 256 the simulated engine ran twice the batch after an outage, every step
    eager (Qwen3-30B-A3B-FP8 ShareGPT: 57 ms between tokens against 8 ms measured)."""
    at_limit = [s["running"] for r in runs for f in r.glob("driver_*.steps.jsonl")
                for s in map(json.loads, f.read_text().splitlines()) if s["waiting"] > 0]
    assert at_limit, "no step with requests waiting: the runs never reach the engine's limit"
    return max(at_limit)


def engine(run: Path, v, seqs: int) -> dict:
    """The engine's configuration from its log; KV bytes per token from the simulator version `v`."""
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    log = sorted(run.glob("driver_1_*.log"))[0].read_text()
    bs = cfg["engine_args"]["block_size"]
    tokens = int(re.search(r"GPU KV cache size: ([\d,]+) tokens", log).group(1).replace(",", ""))
    budget = int(re.search(r"max_num_batched_tokens=(\d+)", log).group(1))
    return {"block_size": bs, "blocks": tokens // bs, "max_batched_tokens": budget, "max_seqs": seqs,
            "kv_bytes_per_token": v.kv_bytes_per_token(cfg, log, tokens), "experts": v.EXPERTS,
            "cache_outputs": getattr(v, "CACHE_OUTPUTS", True),
            "switch_keeps_cache": getattr(v, "SWITCH_KEEPS_CACHE", True)}


def costs(run: Path, coef: dict) -> dict:
    """One upgrade run's costs: Veer's preparation, its GPU turns ([start from the release event, length]: the
    old release stops from the turn's request for a step boundary until it resumes; upgrade.Gate), the old
    release's slowdown between turns (its step periods over what the step-time model predicts for the same batches,
    steps that overlap a turn left out), pause and retirement; a baseline's start-up time."""
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    log = [json.loads(line) for line in (run / "router_phases.jsonl").read_text().splitlines()]
    ph = {}
    for p in log:
        ph.setdefault(p["phase"], p["t"])
    out = {"mode": cfg["mode"], "load": cfg["workload"].get("load"), "run": run.name}
    if cfg["mode"].startswith("shadow"):
        t0, t1 = ph["trigger"], ph["prepared"]
        turns = [(p["t"] - p["w_s"] - p["yield_s"], p["w_s"] + p["yield_s"]) for p in log if p["phase"] == "turn"]
        # unpaced (prepare_gate: false, phase prepare_ungated): no turns, the old release only slows down while the
        # new one prepares beside it; sim.cluster.turns then yields the whole preparation as one gap
        ungated = any(p["phase"] == "prepare_ungated" for p in log)
        assert (turns or ungated) and all(t0 <= a and a + d <= t1 for a, d in turns), f"{run}: turns outside the preparation"
        edges = [t0, *(e for a, d in turns for e in (a, a + d)), t1]
        x = perf.rows(run, list(zip(edges[::2], edges[1::2])))
        pred = np.array([perf.step_time(coef, *r[1:]) for r in x])
        return out | {"prep_s": t1 - t0, "slowdown": float(x[:, 0].sum() / pred.sum()),
                      "slow_q": quantiles(x[:, 0] / pred),
                      "turns": [[a - t0, d] for a, d in turns],
                      "pause_s": ph["released"] - ph["hold"], "retire_s": ph["old_killed"] - ph["released"]}
    if cfg["mode"] == "ckpt":  # measured: KV copied out and the old release killed; start-up; KV copied back, released
        return out | {"save_s": ph["old_killed"] - ph["hold"], "startup_s": ph["new_ready"] - ph["old_killed"],
                      "restore_s": ph["released"] - ph["new_ready"]}
    return out | {"startup_s": ph["released"] - ph["old_killed"]}


def quantiles(ratios: np.ndarray) -> list[float]:
    """Real over predicted step times at every 0.1 percentile (1,001 points): the distribution the simulator samples.
    Per-mille, not per-cent: a few steps 10-30x their prediction (the step after a turn) would otherwise fill the top
    percent of draws, and simulated p99 TBT went 4x too high."""
    return [round(float(v), 4) for v in np.percentile(ratios, np.linspace(0, 100, 1001))]


def noise(runs: list[Path], coef: dict) -> dict:
    """Step-time noise of the no-upgrade runs: real over predicted, for decode-only steps and steps with a prefill."""
    x = np.vstack([perf.rows(r) for r in runs])
    ratio = x[:, 0] / np.array([perf.step_time(coef, *r[1:]) for r in x])
    return {"decode": quantiles(ratio[x[:, 1] == 0]), "prefill": quantiles(ratio[x[:, 1] > 0])}


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("platform")
    a.add_argument("runs", nargs="+", type=Path)
    a = a.parse_args()
    # capacity calibrations, compile caches; suffixed runs (_pool-*, _failed-*, ...) are superseded
    skipped = [r.name for r in a.runs if not (r / "summary.json").exists() or not re.search(r"_\d$", r.name)]
    if skipped:
        print("skipped (not a finished run):", skipped)
    a.runs = [r for r in a.runs if r.name not in skipped]
    cfgs = {r: yaml.safe_load((r / "config.yaml").read_text()) for r in a.runs}
    steady = [r for r in a.runs if cfgs[r]["mode"] == "steady" and cfgs[r]["seed"] == 0]
    held = [r for r in a.runs if cfgs[r]["mode"] == "steady" and cfgs[r]["seed"] != 0]
    upgrades = [r for r in a.runs if cfgs[r]["mode"] in ("shadow", "drain", "restart", "ckpt") and cfgs[r]["seed"] == 0]
    fit_on = steady
    if not steady:  # logged: the documented inputs are no-upgrade runs
        fit_on = [r for r in upgrades if any(r.glob("driver_1_*.steps.jsonl"))]
        print("FALLBACK: no no-upgrade run of seed 0; fitting on the steps before the release event of", [r.name for r in fit_on])
    v = platforms.version(a.platform)
    models = {cfgs[r]["engine_args"]["model"] for r in a.runs}
    assert len(models) == 1, f"one simulator version calibrates one model's runs, got {models}"
    coef = perf.fit(fit_on, held, v.EXPERTS, v.PAD, getattr(v, "PAIR_STEPS", False))
    rows = [costs(r, coef) for r in upgrades]
    phases = []
    for mode, load in sorted({(e["mode"], e["load"] or 0.0) for e in rows}):
        group = [e for e in rows if e["mode"] == mode and (e["load"] or 0.0) == load]
        keys = [k for k in group[0] if k.endswith("_s") or k == "slowdown"]
        assert "turns" not in group[0] or len(group) == 1, f"one turn schedule per load, got {len(group)} runs"
        phases.append({"mode": mode, "load": group[0]["load"], **{k: float(np.median([e[k] for e in group])) for k in keys},
                       **({"turns": group[0]["turns"], "slow_q": group[0]["slow_q"]} if "turns" in group[0] else {}),
                       "runs": [e["run"] for e in group]})
    seen = max_seqs(a.runs)
    seqs = getattr(v, "MAX_SEQS", seen)
    assert seen <= seqs, f"runs held {seen} requests at once, more than the version's limit {seqs}"
    cal = {"platform": a.platform, "version": v.NAME, **engine(a.runs[0], v, seqs), "perf": coef, "phases": phases,
           "noise": noise(fit_on, coef),
           "use_noise": {"step": getattr(v, "STEP_NOISE", False), "prep": getattr(v, "PREP_NOISE", False)},
           "fitted_on": [r.name for r in fit_on], "held_out": [r.name for r in held]}
    out = ROOT / f"results/{datetime.date.today()}_sim-calibration-{a.platform}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(cal, indent=1))
    print(json.dumps({k: v for k, v in cal.items() if k not in ("fitted_on", "held_out")}, indent=1))
    print("->", out / "calibration.json")


if __name__ == "__main__":
    main()
