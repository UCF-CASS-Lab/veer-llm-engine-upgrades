"""Metrics of one run directory. Every definition lives in its function's docstring.

Times are seconds relative to the upgrade trigger unless noted. "Tokens" are output tokens as the
clients received them (loadgen.jsonl.gz), so every number is client-visible.
"""

import functools
import gzip
import json
import math
import re
from pathlib import Path

import numpy as np
import yaml


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    text = gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()
    return [json.loads(l) for l in text.splitlines()]


def load(d: Path) -> dict:
    tl = json.loads((d / "timeline.json").read_text())
    trig = tl["trigger"]
    reqs = _jsonl(d / "loadgen.jsonl.gz")
    for r in reqs:
        r["t_send"] -= trig
        r["events"] = [[t - trig, n] for t, n in r["events"]]
    phases = [{**p, "t": p["t"] - trig} for p in _jsonl(d / "router_phases.jsonl")]
    for log in sorted(d.glob("driver_*.log")):  # driver_<n>_<version>_<role>.log
        for m in re.finditer(r"VEER_PHASE (\{.*\})", log.read_text()):
            p = json.loads(m.group(1))
            phases.append({**p, "t": p["t"] - trig, "driver": log.stem})
    nvml = [{**s, "t": s["t"] - trig} for s in _jsonl(d / "nvml.jsonl")]
    conts = [{**c, "t_issue": c["t_issue"] - trig, "t_first": c["t_first"] - trig} for c in _jsonl(d / "continuations.jsonl")]
    return {"reqs": reqs, "phases": sorted(phases, key=lambda p: p["t"]), "nvml": nvml, "conts": conts,
            "injected": _jsonl(d / "inject.jsonl"),
            "t0": tl["t0"] - trig, "rate": tl["rate"]}


def token_times(reqs: list[dict]) -> np.ndarray:
    """Sorted arrival time of every output token (a chunk of n tokens counts n times)."""
    t = [t for r in reqs for t, n in r["events"] for _ in range(n)]
    return np.sort(np.array(t))


def throughput(times: np.ndarray, start: float, end: float, bin_s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Output tokens per second in `bin_s` bins over [start, end); returns (bin starts, tokens/s)."""
    edges = np.arange(start, end + bin_s, bin_s)
    counts, _ = np.histogram(times, edges)
    return edges[:-1], counts / bin_s


def service_gap(times: np.ndarray, start: float, end: float) -> float:
    """Longest interval inside [start, end] in which no stream receives a token."""
    t = np.concatenate([[start], times[(times > start) & (times < end)], [end]])
    return float(np.diff(t).max())


def stalls(reqs: list[dict]) -> dict:
    """Per-stream stall: max inter-token gap of each request in flight at the trigger (sent before it,
    last token after it); p50, p99 and max over those requests."""
    gaps = [max(np.diff([t for t, _ in r["events"]]), default=0.0) for r in reqs
            if r["t_send"] < 0 and r["events"] and r["events"][-1][0] > 0 and len(r["events"]) > 1]
    return _pcts(gaps, "stall") | {"n_in_flight": len(gaps)}


def time_to_full_capacity(times: np.ndarray, after: float) -> float | None:
    """From the trigger until the 10 s trailing moving average of token throughput is back to ≥ 95% of
    the pre-trigger 60 s mean, after first dropping below it (0 if it never drops; None if it never
    recovers within `after`)."""
    t, tps = throughput(times, -70.0, after)
    pre = tps[(t >= -60) & (t < 0)].mean()
    ma = np.convolve(tps, np.ones(10) / 10, mode="full")[: len(tps)]  # trailing: bin i averages i-9..i
    ok = ma >= 0.95 * pre
    after_trigger = np.where(t >= 0)[0]
    dips = [i for i in after_trigger if not ok[i]]
    if not dips:
        return 0.0
    back = [i for i in after_trigger if i > dips[0] and ok[i]]
    return float(t[back[0]] + 1.0) if back else None  # +1: end of the recovering bin


def goodput_deficit(times: np.ndarray, after: float) -> dict:
    """Tokens not served in [0, after] relative to the pre-trigger 60 s rate (pre_rate × after − served).
    Negative values mean backlog catch-up exceeded the loss; the held-latency view is in `latency`."""
    pre = float(((times >= -60) & (times < 0)).sum() / 60.0)
    served = int(((times >= 0) & (times < after)).sum())
    return {"pre_tok_s": pre, "deficit_tokens": pre * after - served, "deficit_s": (pre * after - served) / pre}


def _pcts(xs: list[float], name: str) -> dict:
    if not xs:
        return {f"{name}_p50": None, f"{name}_p99": None, f"{name}_max": None}
    return {f"{name}_p50": float(np.percentile(xs, 50)), f"{name}_p99": float(np.percentile(xs, 99)),
            f"{name}_max": float(np.max(xs))}


def latency(sel: list[dict], name: str) -> dict:
    """TTFT (send → first token), TPOT ((last − first) / (n − 1) per request) and ITL (every gap between
    consecutive chunks) over the requests `sel`. `summarize` passes three sets: *steady* = sent at or after
    −90 s and finished before the trigger; *window* = active during [0, upgrade end + 10 s), i.e. sent
    before its end and finished after the trigger; *overlap* = active while a shadow engine starts next to
    the old one, [0, new_ready) (empty for other modes)."""
    ttft = [r["events"][0][0] - r["t_send"] for r in sel]
    tpot = [(r["events"][-1][0] - r["events"][0][0]) / (sum(n for _, n in r["events"]) - 1)
            for r in sel if sum(n for _, n in r["events"]) > 1]
    itl = [g for r in sel for g in np.diff([t for t, _ in r["events"]])]
    return {f"{name}_n": len(sel), **_pcts(ttft, f"{name}_ttft"), **_pcts(tpot, f"{name}_tpot"),
            **_pcts(itl, f"{name}_itl")}


def kv_reuse(conts: list[dict], injected: list[dict], block_size: int) -> dict:
    """Continuations: recomputed tokens = prompt tokens − prefix-cache hits (vLLM's num_cached_tokens);
    KV reuse ratio = hits / continuation prompt tokens. Full-block coverage = fraction of continuations of
    injected requests whose hits cover every full block that was computed before the freeze (capped at the
    last full block before the prompt's final token, which vLLM always recomputes)."""
    prompt = sum(c["prompt_len"] for c in conts)
    cached = sum(c["cached"] or 0 for c in conts)
    inj = {i["id"].split("#")[0]: i for i in injected}
    checks = [(c["cached"] or 0) >= min(inj[c["id"]]["computed"], c["prompt_len"] - 1) // block_size * block_size
              for c in conts if c["id"] in inj]
    return {"continuations": len(conts), "continuation_prompt_tokens": prompt, "prefix_hit_tokens": cached,
            "recomputed_tokens": prompt - cached, "kv_reuse_ratio": cached / prompt if prompt else None,
            "full_block_coverage": sum(checks) / len(checks) if checks else None}


def memory(nvml: list[dict], upgrade_end: float) -> dict:
    """GPU memory used (NVML v2): mean over the 30 s before the trigger, peak during [0, upgrade end],
    and peak extra = peak − steady (the overlap cost of running two engines)."""
    steady = [s["used_mib"] for s in nvml if -30 <= s["t"] < 0]
    during = [s["used_mib"] for s in nvml if 0 <= s["t"] <= upgrade_end]
    st = float(np.mean(steady)) if steady else None
    pk = float(max(during)) if during else None
    return {"mem_steady_mib": st, "mem_peak_mib": pk, "mem_peak_extra_mib": pk - st if st and pk else None,
            "sm_mhz_mean": float(np.mean([s["sm_mhz"] for s in nvml])) if nvml else None}


def phase_breakdown(phases: list[dict]) -> dict:
    """Seconds from the trigger to the first occurrence of each named phase after it (router and drivers)."""
    out = {}
    for p in phases:
        key = p["phase"] if "driver" not in p else f"{p['driver'].split('_', 2)[2]}:{p['phase']}"
        if p["t"] >= 0 and key not in out:
            out[key] = p["t"]
    return out


MLPERF_REASONING = {"ttft_s": 2.0, "tpot_s": 0.08}  # MLPerf Inference LoadGen bounds (p99), reasoning profile
MLPERF_LONG_CONTEXT = {"ttft_s": 6.0, "tpot_s": 0.175}  # and long-context profile


def switch_view(reqs: list[dict], ph: dict, mode: str) -> dict:
    """Per-upgrade metrics, from the switch (`hold`) on. Retirement = switch -> old engine gone
    (preparation excluded). Moved = in flight at the switch and continued on the new release (every mode
    but drain); a moved request's gap spans the `released` phase. New arrivals = sent from the switch until
    the requests in flight at it end: TTFT p50/p99 and p99 TPOT. Stalls: each moved request's worst
    inter-token gap; share over 1 s and the worst. Not-yet-emitted = in flight at the switch with no token."""
    sw, rel = ph.get("hold"), ph.get("released")
    if sw is None:
        return {}
    at = [r for r in reqs if r["t_send"] < sw and r["events"] and r["events"][-1][0] > sw]
    moved = [r for r in at if mode != "drain" and rel is not None and r["events"][-1][0] > rel]
    gaps = []  # only requests that had streamed a token before the release; the others are "not yet emitted"
    for r in moved:
        ts = [t for t, _ in r["events"]]
        before = [t for t in ts if t <= rel]
        if before:
            gaps.append(min(t for t in ts if t > rel) - before[-1])
    end = max((r["events"][-1][0] for r in at), default=sw)
    new = [r for r in reqs if sw <= r["t_send"] <= end and r["events"]]
    tpot = [(r["events"][-1][0] - r["events"][0][0]) / (sum(n for _, n in r["events"]) - 1)
            for r in new if sum(n for _, n in r["events"]) > 1]
    stall = [max(np.diff([t for t, _ in r["events"]]), default=0.0) for r in moved]
    pct = lambda xs, q: float(np.percentile(xs, q)) if xs else None
    return {"u_retirement_s": ph["old_killed"] - sw if "old_killed" in ph else None,
            "u_in_flight": len(at), "u_moved": len(moved),
            "u_not_yet_emitted": sum(1 for r in at if r["events"][0][0] > sw),
            "u_moved_gap_p50": pct(gaps, 50), "u_moved_gap_p99": pct(gaps, 99),
            "u_new_n": len(new), "u_new_ttft_p50": pct([r["events"][0][0] - r["t_send"] for r in new], 50),
            "u_new_ttft_p99": pct([r["events"][0][0] - r["t_send"] for r in new], 99), "u_new_tpot_p99": pct(tpot, 99),
            "u_stalled_1s": sum(x > 1 for x in stall) / len(stall) if stall else None,
            "u_worst_stall_s": max(stall, default=None)}




def slo(sel: list[dict], ttft_s: float, tpot_s: float) -> dict:
    """SLO attainment: the fraction of requests in `sel` whose TTFT ≤ `ttft_s` and whose TPOT ≤ `tpot_s`
    (MLPerf LoadGen bounds: reasoning 2 s / 80 ms, long context 6 s / 175 ms; by workload unless the config
    sets `slo`)."""
    ok = [r["events"][0][0] - r["t_send"] <= ttft_s and
          (sum(n for _, n in r["events"]) < 2 or
           (r["events"][-1][0] - r["events"][0][0]) / (sum(n for _, n in r["events"]) - 1) <= tpot_s) for r in sel]
    return {"slo_attainment": sum(ok) / len(ok) if ok else None, "slo_n": len(ok)}


def summarize(d: Path) -> dict:
    run = load(d)
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    after = cfg["timing"]["after"]
    reqs, times = run["reqs"], token_times(run["reqs"])
    phases = phase_breakdown(run["phases"])
    upgrade_end = phases.get("upgrade_done", after)
    failed = [r for r in reqs if r["status"] not in ("ok", "cut")]  # cut: still running when a shorter run ended
    done = [r for r in reqs if r["events"]]
    return {
        "mode": cfg["mode"], "old": cfg["old"], "new": cfg["new"], "seed": cfg["seed"], "rate_req_s": run["rate"],
        "n_requests": len(reqs), "n_failed": len(failed), "failures": [r["status"] for r in failed[:10]],
        "n_cut": sum(r["status"] == "cut" for r in reqs), "n_cut_no_token": sum(r["status"] == "cut" and not r["events"] for r in reqs),
        "upgrade_s": upgrade_end, "service_gap_s": service_gap(times, 0.0, after),
        "time_to_full_capacity_s": time_to_full_capacity(times, after),
        **goodput_deficit(times, after), **stalls(reqs),
        **latency([r for r in done if r["t_send"] >= -90 and r["events"][-1][0] < 0], "steady"),
        **latency([r for r in done if r["t_send"] < upgrade_end + 10 and r["events"][-1][0] >= 0], "window"),
        **latency([r for r in done if cfg["mode"].startswith("shadow") and r["t_send"] < phases.get("new_ready", 0)
                   and r["events"][-1][0] >= 0], "overlap"),
        **kv_reuse(run["conts"], run["injected"], cfg["engine_args"]["block_size"]), **memory(run["nvml"], upgrade_end), "phases": phases,
        # retirement: trigger -> the old release has exited (drain/restart/cold kill it first, shadow last)
        "retirement_s": phases.get("old_killed"), **switch_view(reqs, phases, cfg["mode"]),
        **slo([r for r in done if r["t_send"] < upgrade_end + 10 and r["events"][-1][0] >= 0],
              **cfg.get("slo", MLPERF_LONG_CONTEXT if cfg["workload"]["kind"] == "longbench" else MLPERF_REASONING)),
    }


def upgrade_interval(phases: list[dict], mode: str) -> tuple[float, float] | None:
    """`U` of README.md, in the phases' time base: from the first `trigger` (Veer: the release
    event; the baselines: the switch) to the last end (Veer: the old release gone; the baselines: `released`);
    with several instances, the first start to the last end. None for a run without an upgrade."""
    router = [p for p in phases if "driver" not in p]
    end = [p["t"] for p in router if p["phase"] == ("old_killed" if mode.startswith("shadow") else "released")]
    start = [p["t"] for p in router if p["phase"] == "trigger"]
    return (min(start), max(end)) if start and end else None


def windows(d: Path, span: tuple[float, float] | None = None, w: float = 60.0) -> dict:
    """The before/during/after metrics, in seconds from t0: before = the `w` s before `U`, during = `U`, after =
    the `w` s after it. Per window: requests sent in it and their TTFT p50/p99, the time between chunks delivered in
    it (TBT) p50/p99, and output tokens/s. `span` (from t0) imposes another run's `U`: the no-upgrade reference is
    measured over the seconds of the method it is compared with."""
    run, cfg = load(d), yaml.safe_load((d / "config.yaml").read_text())
    shift = -run["t0"]  # trigger-relative -> t0-relative
    if span is None:
        u = upgrade_interval(run["phases"], cfg["mode"])
        assert u is not None, f"{d}: no upgrade interval; pass the span of the run it is compared with"
        span = (u[0] + shift, u[1] + shift)
    out = {"u_start_s": span[0], "update_s": span[1] - span[0]}
    for name, (a, b) in {"before": (span[0] - w, span[0]), "during": span, "after": (span[1], span[1] + w)}.items():
        sent = [r for r in run["reqs"] if a <= r["t_send"] + shift < b and r["events"]]
        gaps = [t2 - t1 for r in run["reqs"] for (t1, _), (t2, _) in zip(r["events"], r["events"][1:]) if a <= t2 + shift < b]
        ttft = [r["events"][0][0] - r["t_send"] for r in sent]
        tokens = sum(n for r in run["reqs"] for t, n in r["events"] if a <= t + shift < b)
        pct = lambda xs, q: float(np.percentile(xs, q)) if xs else None
        out |= {f"{name}_n": len(sent), f"{name}_ttft_p50": pct(ttft, 50), f"{name}_ttft_p99": pct(ttft, 99),
                f"{name}_tbt_p50": pct(gaps, 50), f"{name}_tbt_p99": pct(gaps, 99),
                f"{name}_tok_s": tokens / (b - a) if b > a else None}
    ph = phase_breakdown(run["phases"])
    out["held_s"] = ph["released"] - ph["hold"] if "released" in ph and "hold" in ph else None
    return out


def _ttft(r: dict) -> float:
    return r["events"][0][0] - r["t_send"]


def _tpot(r: dict) -> float:
    """Over the tokens received (a cut request: so far); 0 for a one-token response."""
    return (r["events"][-1][0] - r["events"][0][0]) / max(1, sum(n for _, n in r["events"]) - 1)


def _gap(r: dict) -> float:
    """The request's longest gap between consecutive chunks; 0 for a single chunk."""
    return max(np.diff([t for t, _ in r["events"]]), default=0.0)


# The SLO's reference load per (platform tag, workload): 100% of the calibrated capacity, the matrix's highest load
#. The SLO's bounds come from the no-upgrade run there; the test loads are 30, 50 and 80% of it.
# Closed loop (agents): 100% = the fewest agents whose throughput reaches the calibration's peak. Runs with the router
# fix (ac2effd) or free of its stalls only. DSv4: ShareGPT 100% (4.51 req/s, p99 TTFT 0.76 s; it queues at 120%),
# OpenR1 100% (0.353 req/s; it queues only at 300%: its burst calibration, 96 requests for 128 batch slots,
# understates its capacity), OpenSWE 32 agents ("a32", the calibration's throughput peak).
SLO_KNEE_LOAD = {"moe30": {"sharegpt": 100, "openr1": 100, "openswe": 100},
                 "dsv4": {"sharegpt": 100, "openr1": 100, "openswe": "a32"}}


def _e2e(r: dict) -> float:
    return r["events"][-1][0] - r["t_send"]


def _closed(reqs: list[dict]) -> bool:
    """Closed-loop agents (OpenSWE): every record is one call of a session."""
    return bool(reqs) and all("session" in r for r in reqs)


@functools.cache
def slo_bounds(knee: Path) -> dict:
    """The SLO's bounds for a (model, platform, workload), from the completed requests of every seed's no-upgrade run
    at the reference load (`knee`, any seed), over the whole run. Open loop: the p99 TTFT and TPOT.
    Closed loop (agents): the p99 end-to-end latency of a call.
    One set for every load of the workload, frozen and shared by every method."""
    pattern = "*_" + re.sub(r"_\d$", "_[0-9]", knee.name.split("_", 1)[1])
    seeds = sorted(p for p in knee.parent.glob(pattern) if (p / "summary.json").exists())
    assert knee in seeds, f"{knee}: not among its cell's no-upgrade runs {pattern}"
    reqs = [r for p in seeds for r in load(p)["reqs"] if r["status"] == "ok" and r["events"]]
    base = {"slo_seeds": len(seeds), "slo_knee": knee.name}
    if _closed(reqs):
        return {"slo_closed": True, "slo_e2e_s": float(np.percentile([_e2e(r) for r in reqs], 99)), **base}
    return {"slo_closed": False, "slo_ttft_s": float(np.percentile([_ttft(r) for r in reqs], 99)),
            "slo_tpot_s": float(np.percentile([_tpot(r) for r in reqs], 99)), **base}


def slo_relative(d: Path, ref: Path, knee: Path, span: tuple[float, float], w: float = 60.0, scale: float = 1.0) -> dict:
    """SLO attainment over the requests sent from `w` s before `U` (`span`, from t0) to `w` s after it. Target: at
    least 95%. A request without any token is a miss.
    Open loop: the share whose TTFT and TPOT are within `scale` x `slo_bounds(knee)`; the denominator is the larger of
    this run's and the no-upgrade run's (`ref`, same load) requests in those seconds (equal for an open loop).
    Closed loop (agents): the share of the calls sent whose end-to-end latency is within `scale` x the bound; the
    throughput the agents lose is reported beside it as `agent_goodput`: calls completed (sent in those seconds) over
    the no-upgrade run's."""
    def sent(run_dir: Path) -> list[dict]:
        run = load(run_dir)
        return [r for r in run["reqs"] if span[0] - w <= r["t_send"] - run["t0"] < span[1] + w]
    b = slo_bounds(knee)
    mine, theirs = sent(d), sent(ref)
    if b["slo_closed"]:
        ok = sum(bool(r["events"]) and r["status"] == "ok" and _e2e(r) <= scale * b["slo_e2e_s"] for r in mine)
        done = lambda rs: sum(r["status"] == "ok" for r in rs)
        return {"slo_rel": ok / len(mine) if mine else None, "slo_rel_n": len(mine), "slo_rel_unsent": 0,
                "agent_goodput": done(mine) / done(theirs) if done(theirs) else None, **b}
    ok = sum(bool(r["events"]) and _ttft(r) <= scale * b["slo_ttft_s"] and _tpot(r) <= scale * b["slo_tpot_s"]
             for r in mine)
    n = max(len(mine), len(theirs))
    return {"slo_rel": ok / n if n else None, "slo_rel_n": n, "slo_rel_unsent": n - len(mine), **b}


# Fleet runs (sim, `records: compact`): per-request arrays instead of per-token records.
def load_compact(d: Path) -> dict:
    """A compact simulated fleet run (sim records: compact): per-request arrays, tokens per second, and the
    time-between-tokens histogram as (second, bucket, count) rows; times from t0."""
    z = np.load(d / "requests.npz")
    h = np.load(d / "tbt.npz")
    phases = [json.loads(l) for l in (d / "router_phases.jsonl").read_text().splitlines()]
    return {**{k: z[k] for k in z.files}, "tok_sec": h["tok_sec"], "tok_n": h["tok_n"], "tbt": h["tbt"],
            "bucket_s": h["bucket_s"], "bin_s": float(h["bin_s"]), "tok_bin_s": float(h["tok_bin_s"]), "phases": phases}


def _hist_pct(counts: np.ndarray, centers: np.ndarray, q: float) -> float | None:
    total = counts.sum()
    if not total:
        return None
    return float(centers[np.searchsorted(np.cumsum(counts), q / 100 * total)])


def compact_windows(d: Path, span: tuple[float, float] | None = None, w: float = 60.0) -> dict:
    """Before/during/after windows of a compact fleet run (`windows` for full records): TTFT p50/p99 of the
    requests sent in each window, time-between-tokens p50/p99 from the histogram (bucket resolution 2.9%), and
    output tokens/s (0.1-s bins). `U` from the first `trigger` to the last end (Veer: old release gone; others: released)."""
    r = load_compact(d)
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    if span is None:
        span = upgrade_interval(r["phases"], cfg["mode"])
    out = {"u_start_s": span[0], "update_s": span[1] - span[0]}
    has = r["first"] >= 0
    for name, (a, b) in {"before": (span[0] - w, span[0]), "during": span, "after": (span[1], span[1] + w)}.items():
        sel = has & (r["t_send"] >= a) & (r["t_send"] < b)
        ttft = r["first"][sel] - r["t_send"][sel]
        t = r["tbt"][:, 0] * r["bin_s"]
        rows = r["tbt"][(t >= a) & (t < b)]
        counts = np.bincount(rows[:, 1], weights=rows[:, 2], minlength=len(r["bucket_s"]))
        tt = r["tok_sec"] * r["tok_bin_s"]
        toks = r["tok_n"][(tt >= a) & (tt < b)].sum()
        out |= {f"{name}_n": int(sel.sum()), f"{name}_ttft_p50": float(np.percentile(ttft, 50)) if len(ttft) else None,
                f"{name}_ttft_p99": float(np.percentile(ttft, 99)) if len(ttft) else None,
                f"{name}_tbt_p50": _hist_pct(counts, r["bucket_s"], 50), f"{name}_tbt_p99": _hist_pct(counts, r["bucket_s"], 99),
                f"{name}_tok_s": float(toks / (b - a)) if b > a else None}
    holds = [p["t"] for p in r["phases"] if p["phase"] == "hold"]
    rel = [p["t"] for p in r["phases"] if p["phase"] == "released"]
    out["held_s"] = min(rel) - min(holds) if holds and rel else None
    return out


def request_arrays(d: Path) -> dict:
    """A simulated fleet run's per-request arrays (`load_compact`'s t_send, first, last, n, gap, cut). N = 8 fleets keep
    full records (run_fleet.py), so their arrays are derived from them: first and last token times, tokens, the
    longest gap; -1 for a request without a token."""
    if (d / "requests.npz").exists():
        return load_compact(d)
    run = load(d)
    reqs, t0 = run["reqs"], run["t0"]
    ev = [r["events"] for r in reqs]
    return {"t_send": np.array([r["t_send"] - t0 for r in reqs]),
            "first": np.array([e[0][0] - t0 if e else -1.0 for e in ev]),
            "last": np.array([e[-1][0] - t0 if e else -1.0 for e in ev]),
            "n": np.array([sum(k for _, k in e) for e in ev]),
            "gap": np.array([max((b[0] - a[0] for a, b in zip(e, e[1:])), default=0.0) for e in ev]),
            "cut": np.array([r["status"] == "cut" for r in reqs])}


def compact_ok(d: Path, ref: Path, steady: tuple[float, float] = (60.0, 600.0), factor: float = 2.0,
               stall_s: float | None = None, bound: dict | None = None) -> dict:
    """Per request of a compact fleet run: its send time and whether its TTFT and TPOT are both within `factor` x the
    p99 of the no-upgrade run `ref` over its steady window, `steady` seconds after its release event (the load is
    stationary after the warm-up before the release, so a fixed window stands for any seconds). No token: a miss.
    `stall_s` (stall-based SLO): instead of the TPOT, no gap between tokens may exceed `stall_s` seconds; a request
    cut at the end of the run counts its open gap, from its last token to the run's last token. A closed-loop agent
    stalled by an outage sends nothing else, and a mean TPOT averages a one-minute stall away.
    `bound` (MLPERF_REASONING, MLPERF_LONG_CONTEXT): fixed TTFT and TPOT limits instead of the reference's p99s; with
    `e2e_s` (closed loop), a call's end-to-end latency instead."""
    def ttft_tpot(r: dict, sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ttft = np.where(r["first"][sel] >= 0, r["first"][sel] - r["t_send"][sel], np.inf)
        tpot = np.where(r["n"][sel] > 1, (r["last"][sel] - r["first"][sel]) / np.maximum(1, r["n"][sel] - 1), 0.0)
        return ttft, tpot
    if bound and "e2e_s" in bound:  # closed loop (OpenSWE): a call's end-to-end latency; unfinished: a miss
        r = request_arrays(d)
        e2e = np.where((r["last"] >= 0) & ~r["cut"], r["last"] - r["t_send"], np.inf)
        return {"t_send": r["t_send"], "ok": e2e <= bound["e2e_s"], "ttft_s": None, "tpot_s": None}
    if bound:
        lim_ttft, lim_tpot = bound["ttft_s"], bound["tpot_s"]
    else:
        b = request_arrays(ref)
        t = yaml.safe_load((ref / "config.yaml").read_text())["timing"]["trigger"]
        sel = (b["t_send"] >= t + steady[0]) & (b["t_send"] < t + steady[1]) & (b["first"] >= 0)
        bt, bp = ttft_tpot(b, sel)
        lim_ttft, lim_tpot = factor * float(np.percentile(bt, 99)), factor * float(np.percentile(bp, 99))
    r = request_arrays(d)
    tt, tp = ttft_tpot(r, np.ones(len(r["t_send"]), bool))
    if stall_s is None:
        return {"t_send": r["t_send"], "ok": (tt <= lim_ttft) & (tp <= lim_tpot), "ttft_s": lim_ttft, "tpot_s": lim_tpot}
    end = r["last"].max()
    gap = np.where(r["cut"] & (r["last"] >= 0), np.maximum(r["gap"], end - r["last"]), r["gap"])
    return {"t_send": r["t_send"], "ok": (tt <= lim_ttft) & (gap <= stall_s), "ttft_s": lim_ttft, "tpot_s": None}


def compact_slo(d: Path, ref: Path, span: tuple[float, float], steady: tuple[float, float] = (60.0, 600.0),
                w: float = 60.0, factor: float = 2.0, stall_s: float | None = None, bound: dict | None = None) -> dict:
    """Relative SLO attainment for compact fleet runs: of the requests sent from `w` s before `U` to `w` s after it,
    the share within the thresholds of `compact_ok`. A run with `send_end_s` (sim `finish`) is scored only on the
    requests it sent before then, each run to its end: the no-upgrade run's then stands for the seconds it covers."""
    c = compact_ok(d, ref, steady, factor, stall_s, bound)
    end = json.loads((d / "summary.json").read_text()).get("send_end_s", math.inf)
    ok = c["ok"][(c["t_send"] >= span[0] - w) & (c["t_send"] < min(span[1] + w, end))]
    n = len(ok)  # closed loop: of the calls sent; calls a stalled agent never sent are not misses
    return {"slo_rel": float(ok.sum() / n) if n else None, "slo_rel_n": n, "slo_rel_ttft_s": c["ttft_s"],
            "slo_rel_tpot_s": c["tpot_s"]}
