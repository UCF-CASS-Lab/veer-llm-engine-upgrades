"""Simulated runs (README.md).

    python -m sim.run configs/sim/<name>.yaml        ->  results/<date>_sim-<name>_<seed>/
    python -m sim.run --replay results/<real run> ... --calibration <calibration.json>

A config names: `calibration` (a calibration.json of sim.calibrate), `model`, `workload` and `timing` as the real
runs', `seed`, `mode` (steady, shadow, drain, restart, migrate), `instances`, `k` (instances upgraded at a time),
`link` ({gbit_s, latency_s}; migrate only), and the load: `workload.rate` or `workload.agents`, or `workload.load`,
scaled to the fleet from the single-instance capacity of the real runs (`instances` × bench.run's rate or agents).

`--replay` runs each real run again at N = 1 (its records, seed, rate or agents, method and timeline), and writes
validation.json next to the simulated run: for each metric, the real and simulated value and the relative error,
and a figure of both throughput timelines. Over all replayed runs it prints the median error per metric against
the thresholds fixed before the comparison (p50 metrics 15%, p99 metrics 25%)."""

import argparse
import datetime
import gzip
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench import metrics  # noqa: E402
from bench.run import agents_of, rate_of  # noqa: E402
from sim import trace  # noqa: E402
from sim.cluster import BIN_S, TBT_BUCKETS, TOK_BIN_S, Cluster, bucket_s  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
METRICS = [f"{w}_{m}" for w in ("before", "during", "after") for m in ("ttft_p50", "ttft_p99", "tbt_p50", "tbt_p99", "tok_s")]
METRICS += ["held_s", "update_s"]
# A fleet's k is safe when its SLO attainment is within this of the no-upgrade fleet's over the same seconds: Qwen3-30B-A3B-FP8 ShareGPT at 80% keeps only ~97% without an upgrade (the TPOT bound is ~its
# own p99), so an absolute 95% left no method safe at any k.
SAFE_MARGIN = 0.02
HOST_GBYTE_S = 25.0  # KV checkpointing: GB/s per GPU to host memory (assumed, not measured)


def cluster(cfg: dict) -> tuple[Cluster, dict, float, int]:
    found = sorted(ROOT.glob(cfg["calibration"]))  # a path or a pattern: the newest match
    assert found, f"no calibration matches {cfg['calibration']}"
    cal = json.loads(found[-1].read_text())
    w = cfg["workload"]
    reqs = trace.records(w, cfg["model"], w["n_requests"], cfg["seed"])
    n = cfg["instances"]
    rate = w["rate"] if "rate" in w else 0.0 if w.get("closed") else n * rate_of(cfg, reqs)[0]
    agents = (w["agents"] if "agents" in w else n * agents_of(cfg)) if w.get("closed") else 0
    return Cluster(cfg, cal, reqs, rate, agents), cal, rate, agents


def simulate(cfg: dict, out: Path) -> Path:
    c, cal, rate, agents = cluster(cfg)
    write(out, cfg, cal, c, c.run(), rate, agents)
    print(f"{out.name}: simulated", flush=True)
    return out


def out_dir(cfg: dict) -> Path:
    return ROOT / f"results/{datetime.date.today()}_sim-{cfg['name']}_{cfg['seed']}"


def group(cfgs: list[dict], jobs: int) -> int:
    """Several runs that differ only in method, k or length (name, mode, k, timing.steady_after): the events before
    the release event do not depend on those, so they are simulated once, and each run continues from there in a
    child process (fork: a copy-on-write copy of the state), at most `jobs` at a time. The same results as running
    each alone (tests/test_sim.py). Returns the number of failed runs."""
    import os

    same = lambda c: ({k: v for k, v in c.items() if k not in ("name", "mode", "k")},
                      {k: v for k, v in c["timing"].items() if k != "steady_after"})
    strip = lambda c: (same(c)[0] | {"timing": same(c)[1]})
    assert all(strip(c) == strip(cfgs[0]) for c in cfgs), "grouped runs differ in more than method, k or length"
    c, cal, rate, agents = cluster(cfgs[0])
    assert len({c.t["prepare_at"] if x["mode"] == "shadow" else c.t["trigger"] for x in cfgs}) == 1, "release times differ"
    c.run_to_release()
    print(f"{cfgs[0]['name']}: shared until the release event at {c.release_at[0]} s", flush=True)
    children, failed = {}, 0
    for cfg in cfgs:
        while len(children) >= jobs:
            pid, status = os.wait()
            failed += status != 0
            children.pop(pid, None)
        pid = os.fork()
        if pid == 0:
            try:
                c.adopt(cfg)
                write(out_dir(cfg), cfg, cal, c, c.run(), rate, agents)
                print(f"{out_dir(cfg).name}: simulated", flush=True)
                os._exit(0)
            except BaseException:
                import traceback
                traceback.print_exc()
                os._exit(1)
        children[pid] = cfg
    while children:
        pid, status = os.wait()
        failed += status != 0
        children.pop(pid, None)
    return failed


def finished(cfg: dict) -> Path | None:
    found = sorted(ROOT.glob(f"results/*_sim-{cfg['name']}_{cfg['seed']}/summary.json"))
    return found[-1].parent if found else None


def search(cfgs: list[dict], jobs: int, margin: float = SAFE_MARGIN, ahead: int = 3) -> int:
    """Like `group`, but per method only down to its largest safe k: the k from largest to smallest, until a run's SLO
    attainment (bench.metrics.compact_slo with the configs' `slo_bound`) is within `margin` of the group's no-upgrade
    run's over the same seconds (simulated first). The largest safe k and its fleet time are what the fleet figure shows, so
    the smaller k never change them. Runs that already exist are read, not simulated
    again. Returns the number of failed runs."""
    import os
    steady = [c for c in cfgs if c["mode"] == "steady"]
    assert len(steady) == 1 and all("slo_bound" in c for c in cfgs), "search: one no-upgrade run and slo_bound in every config"
    chains = {}
    for cfg in cfgs:
        if cfg["mode"] != "steady":
            chains.setdefault(cfg["mode"], []).append(cfg)
    for chain in chains.values():
        chain.sort(key=lambda c: -c["k"])
    state = {}

    def shared():
        if not state:
            c, cal, rate, agents = cluster(cfgs[0])
            c.run_to_release()
            print(f"{cfgs[0]['name']}: shared until the release event at {c.release_at[0]} s", flush=True)
            state.update(c=c, cal=cal, rate=rate, agents=agents)
        return state

    def start(cfg: dict) -> int:
        s = shared()
        pid = os.fork()
        if pid == 0:
            try:
                s["c"].adopt(cfg)
                write(out_dir(cfg), cfg, s["cal"], s["c"], s["c"].run(), s["rate"], s["agents"])
                print(f"{out_dir(cfg).name}: simulated", flush=True)
                os._exit(0)
            except BaseException:
                import traceback
                traceback.print_exc()
                os._exit(1)
        return pid

    failed = 0
    if not finished(steady[0]):
        _, status = os.waitpid(start(steady[0]), 0)
        assert status == 0, f"{steady[0]['name']}: the no-upgrade run failed"
    ref = finished(steady[0])

    def safe(cfg: dict) -> bool:
        d = finished(cfg)
        s = json.loads((d / "summary.json").read_text())
        span = (s["u_start_s"], s["u_start_s"] + s["update_s"])
        slo = metrics.compact_slo(d, ref, span, bound=cfg["slo_bound"])["slo_rel"]
        base = metrics.compact_slo(ref, ref, span, bound=cfg["slo_bound"])["slo_rel"]
        ok = slo >= base - margin
        print(f"{d.name}: SLO {100 * slo:.1f}% (no upgrade {100 * base:.1f}%){' safe: smaller k skipped' if ok else ''}", flush=True)
        return ok

    # Up to `ahead` k of a method run at once: the result is the
    # same as one at a time, the first safe k from the largest, and a run below a known safe k is stopped unread.
    res = {m: {} for m in chains}  # mode -> k -> safe

    def resolved(mode: str) -> bool:
        for cfg in chains[mode]:
            if cfg["k"] not in res[mode]:
                return False
            if res[mode][cfg["k"]]:
                return True
        return True

    def floor(mode: str) -> int:
        return max((k for k, ok in res[mode].items() if ok), default=0)

    children = {}
    while True:
        for mode in chains:  # existing runs are scored in passing, the next missing ones started
            busy = sum(c["mode"] == mode for c in children.values())
            for cfg in chains[mode]:
                if resolved(mode) or busy >= ahead or len(children) >= jobs:
                    break
                if cfg["k"] in res[mode] or cfg["k"] <= floor(mode) or cfg in children.values():
                    continue
                if finished(cfg):
                    res[mode][cfg["k"]] = safe(cfg)
                else:
                    children[start(cfg)] = cfg
                    busy += 1
        if not children:
            break
        pid, status = os.wait()
        cfg = children.pop(pid)
        if status != 0:
            if cfg["k"] > floor(cfg["mode"]):  # one stopped below a safe k is no failure
                failed += 1
                res[cfg["mode"]][cfg["k"]] = False  # the search goes on below it
            continue
        res[cfg["mode"]][cfg["k"]] = safe(cfg)
        for p, c in list(children.items()):  # runs below a safe k cannot change the result
            if c["mode"] == cfg["mode"] and c["k"] < floor(c["mode"]):
                os.kill(p, 9)
    if not failed:
        for mode in chains:
            wave = floor(mode)
            print(f"{steady[0]['name']} seed={steady[0]['seed']} {mode}: largest passing wave = {wave or 'none'}", flush=True)
    return failed


def write(out: Path, cfg: dict, cal: dict, c: Cluster, records: list[dict], rate: float, agents: int) -> None:
    """A simulated run in the files of a real one, so that bench.metrics reads both alike."""
    out.mkdir(parents=True, exist_ok=False)
    hold = next((p["t"] for p in c.phases if p["phase"] in ("hold", "trigger")), 0.0)
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "old": "simulated", "new": "simulated",
                                                     "engine_args": {"block_size": cal["block_size"]}}, sort_keys=False))
    (out / "timeline.json").write_text(json.dumps({"t0": 0.0, "trigger": hold, "rate": rate, "agents": agents}))
    (out / "router_phases.jsonl").write_text("".join(json.dumps(p) + "\n" for p in c.phases))
    if c.compact:  # per-request arrays and histograms (README.md), no per-token records
        f = lambda k: np.array([-1.0 if x[k] is None else x[k] for x in records])
        np.savez_compressed(out / "requests.npz", t_send=f("t_send"), first=f("first"), last=f("last"), n=f("n").astype(int),
                            gap=f("gap"), prompt_len=f("prompt_len").astype(int),
                            cut=np.array([x["status"] == "cut" for x in records]))
        tok = sorted(c.tokens.items())
        np.savez_compressed(out / "tbt.npz", tok_sec=np.array([k for k, _ in tok]), tok_n=np.array([v for _, v in tok]),
                            tbt=np.array([(s, b, v) for (s, b), v in sorted(c.tbt.items())]).reshape(-1, 3),
                            bucket_s=np.array([bucket_s(b) for b in range(TBT_BUCKETS)]), bin_s=BIN_S, tok_bin_s=TOK_BIN_S)
    else:
        with gzip.open(out / "loadgen.jsonl.gz", "wt") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in records)
    summary = {"simulated": True, "mode": cfg["mode"], "n_requests": len(records), "n_failed": 0,
               "n_cut": sum(r["status"] == "cut" for r in records), "instances": cfg["instances"], "k": cfg.get("k"),
               **({"send_end_s": c.until} if "finish" in cfg["timing"] else {})}  # requests sent later: not scored
    if cfg["mode"] != "steady":
        summary |= (metrics.compact_windows if c.compact else metrics.windows)(out)
        summary["recomputed_tokens"] = c.recomputed
        if not c.compact:  # the pause of the requests in flight at the switch, as bench.metrics.summarize reports it
            run = metrics.load(out)
            summary |= metrics.switch_view(run["reqs"], metrics.phase_breakdown(run["phases"]), cfg["mode"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


def span_of(run: Path) -> tuple[float, float]:
    """A run's `U` from t0; for a run without an upgrade, the release event (an empty `U`)."""
    d, cfg = metrics.load(run), yaml.safe_load((run / "config.yaml").read_text())
    u = metrics.upgrade_interval(d["phases"], cfg["mode"])
    if u is None:
        t = next(p["t"] for p in d["phases"] if p["phase"] == "trigger" and "driver" not in p)
        u = (t, t)
    return u[0] - d["t0"], u[1] - d["t0"]


def replay(real: Path, calibration: str, mode: str | None = None) -> dict | None:
    """`mode`: simulate another method on the real run's records, seed and timeline (a method without real runs,
    e.g. ckpt on a restart run) -> results/<date>_sim-<mode>-<run>/, with no validation."""
    cfg = yaml.safe_load((real / "config.yaml").read_text())
    tl = json.loads((real / "timeline.json").read_text())
    w = {**cfg["workload"], **({"agents": tl["agents"]} if tl.get("agents") else {"rate": tl["rate"]})}
    name = f"{mode}-" if mode else "replay-"
    sim_cfg = {"name": name + real.name.split('_', 1)[1], "calibration": calibration, "model": cfg["model"],
               "workload": w, "seed": cfg["seed"], "mode": mode or cfg["mode"], "instances": 1, "k": 1,
               "timing": cfg["timing"],
               "host_link": {"gbyte_s": HOST_GBYTE_S, "gpus": len(cfg["gpus"])}}  # each GPU copies its share
    out = simulate(sim_cfg, ROOT / f"results/{datetime.date.today()}_sim-{sim_cfg['name']}")
    if mode:
        return None
    a, b = metrics.windows(real, span_of(real)), metrics.windows(out, span_of(out))
    rows = {k: {"real": a.get(k), "simulated": b.get(k),
                "error": abs(b[k] - a[k]) / a[k] if a.get(k) and b.get(k) is not None else None} for k in METRICS}
    (out / "validation.json").write_text(json.dumps({"real": str(real), "metrics": rows}, indent=1))
    fig, ax = plt.subplots(figsize=(5, 2))
    for d, label in ((real, "real"), (out, "simulated")):
        run = metrics.load(d)
        t = metrics.token_times(run["reqs"]) - run["t0"]
        x, y = metrics.throughput(t, 0, t.max(), 5.0)
        ax.plot(x, y, label=label)
    ax.set(xlabel="s from start of load", ylabel="output tok/s")
    ax.legend()
    fig.savefig(out / "validation.png", bbox_inches="tight", dpi=150)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("config", nargs="*", help="several: one shared run up to the release event (group)")
    p.add_argument("--jobs", type=int, default=8, help="several configs: runs continued in parallel")
    p.add_argument("--replay", nargs="+", type=Path)
    p.add_argument("--calibration")
    p.add_argument("--mode", help="--replay: simulate this method instead of the run's own (no validation)")
    p.add_argument("--search", action="store_true", help="several configs: per method only down to its largest safe k")
    p.add_argument("--ahead", type=int, default=3, help="--search: k of one method simulated at once")
    a = p.parse_args()
    if not a.replay:
        cfgs = [yaml.safe_load(Path(x).read_text()) for x in a.config]
        if len(cfgs) == 1:
            simulate(cfgs[0], out_dir(cfgs[0]))
        else:
            raise SystemExit(search(cfgs, a.jobs, ahead=a.ahead) if a.search else group(cfgs, a.jobs))
        return
    assert a.calibration, "--replay needs --calibration"
    if a.mode:
        for r in a.replay:
            replay(r, a.calibration, a.mode)
        return
    errors = [replay(r, a.calibration) for r in a.replay]
    print(f"{'metric':18} {'median error':>12} {'threshold':>9}")
    for k in METRICS:
        e = [x[k]["error"] for x in errors if x[k]["error"] is not None]
        limit = 0.25 if "p99" in k else 0.15
        if e:
            print(f"{k:18} {np.median(e):12.1%} {limit:9.0%} {'ok' if np.median(e) <= limit else 'MISS'}")


if __name__ == "__main__":
    main()
