"""One experiment: `python -m bench.run configs/exp/<name>.yaml [--modes a,b] [--seeds 0,1] [--calibrate]`.

For every (mode, seed) it writes results/<date>_<name>-<mode>_<seed>/: the resolved config, manifest.json,
raw logs of every process, loadgen.jsonl.gz (per-token timestamps), nvml.jsonl (10 Hz), router phases,
summary.json and figures. `--calibrate` instead measures the old release's saturation throughput and
writes results/<date>_<name>_calibration/calibration.json, which configs reference to set rates.
"""

import argparse
import asyncio
import datetime
import gzip
import json
import math
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import aiohttp
import numpy as np
import pynvml as nv
import yaml

from bench import loadgen, metrics, plot
from veer.router import gpus

ROOT = Path(__file__).resolve().parents[1]
# Role of the engine serving before the trigger; "vanilla" runs without the keeper.
FIRST_ROLE = {"drain": "vanilla", "restart": "vanilla", "steady": "vanilla", "steady-keeper": "fresh", "ckpt": "fresh",
              "cold": "fresh", "cold-nokv": "fresh", "shadow": "fresh", "shadow-nokv": "fresh"}
WORKER = "veer.vllm_adapter.worker.VeerWorker"
ROLES = {  # per-role engine args and env; a config's `roles` entries are merged over these
    "fresh": {"engine_args": {"worker_cls": WORKER}, "env": {"VEER_ROLE": "fresh"}},
    "attach": {"engine_args": {"worker_cls": WORKER, "load_format": "veer"}, "env": {"VEER_ROLE": "attach"}},
}


def roles(cfg: dict) -> dict:
    out = {k: {"engine_args": dict(v["engine_args"]), "env": dict(v["env"])} for k, v in ROLES.items()}
    for k, v in cfg.get("roles", {}).items():
        out.setdefault(k, {"engine_args": {}, "env": {}})
        out[k]["engine_args"].update(v.get("engine_args", {}))
        out[k]["env"].update(v.get("env", {}))
    # attach-weights (weights bound, fresh KV) starts under the same constraints as attach
    out["attach-weights"] = {"engine_args": dict(out["attach"]["engine_args"]), "env": {**out["attach"]["env"], "VEER_ROLE": "attach-weights"}}
    return out


def start_keeper(gpu: str, out: Path) -> subprocess.Popen:
    """The GPU's keeper (tools env); returns once it listens."""
    log = out / f"keeper_{gpu}.log"
    proc = subprocess.Popen([ROOT / ".venv/bin/python", "-m", "veer.keeper"], cwd=ROOT,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, stdout=open(log, "w"),
                            stderr=subprocess.STDOUT)
    while "keeper ready" not in log.read_text():
        assert proc.poll() is None, f"keeper exited: {log.read_text()}"
        time.sleep(0.1)
    return proc


def start_keepers(cfg: dict, out: Path) -> list[subprocess.Popen]:
    """One keeper per GPU of the run (one per tensor-parallel rank)."""
    return [start_keeper(gpu, out) for gpu in gpus(cfg)]


def stop(procs: list[subprocess.Popen]) -> None:
    for proc in procs:
        proc.terminate()
        proc.wait(30)


def clean(cfg: dict) -> None:
    for gpu in gpus(cfg):
        subprocess.run([ROOT / "scripts/gpu_clean.sh", gpu], check=True)


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=ROOT).stdout.strip()


def manifest(cfg: dict, seed: int) -> dict:
    gpu = [sh(f"nvidia-smi --id={g} --query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,"
              "clocks.applications.graphics,power.limit,temperature.gpu --format=csv,noheader") for g in gpus(cfg)]
    sums = dict(reversed(l.split()) for l in (ROOT / "configs/asset_checksums.sha256").read_text().splitlines())
    return {
        "git_commit": sh("git rev-parse HEAD"), "git_dirty": sh("git status --porcelain -- . ':!results'").splitlines(),
        "vllm_old": cfg["old"], "vllm_new": cfg["new"],
        "pip_freeze": {v: (ROOT / f"envs/vllm-{v}.freeze.txt").read_text().splitlines() for v in {cfg["old"], cfg["new"]}},
        "model": cfg["model_id"], "model_revision": cfg["model_revision"],
        "dataset_sha256": sums.get("assets/sharegpt"), "gpu": gpu,
        "cuda_driver": sh("nvidia-smi | grep -o 'CUDA Version: [0-9.]*'"), "seed": seed,
        "start_time": datetime.datetime.now().isoformat(timespec="seconds"),
    }


class Sampler(threading.Thread):
    """NVML at 10 Hz over the run's GPUs: used memory (v2, excludes driver reserve) per GPU and in total,
    mean SM clock, total power and per-GPU utilization."""

    def __init__(self, uuids: list[str]):
        super().__init__(daemon=True)
        nv.nvmlInit()
        self.hs, self.rows, self.stop = [nv.nvmlDeviceGetHandleByUUID(g) for g in uuids], [], threading.Event()

    def run(self) -> None:
        while not self.stop.wait(0.1):
            used = [nv.nvmlDeviceGetMemoryInfo(h, nv.nvmlMemory_v2).used >> 20 for h in self.hs]
            self.rows.append({"t": time.time(), "used_mib": sum(used), "per_gpu_mib": used,
                              "sm_mhz": sum(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM) for h in self.hs) / len(self.hs),
                              "power_w": sum(nv.nvmlDeviceGetPowerUsage(h) for h in self.hs) / 1000,
                              "util_pct": [nv.nvmlDeviceGetUtilizationRates(h).gpu for h in self.hs]})


def start_router(cfg: dict, mode: str, out: Path) -> tuple[subprocess.Popen, str]:
    port = cfg["port_base"]
    rc = {"port": port, "driver_ports": [port + 1, port + 2], "gpus": gpus(cfg), "log_dir": str(out),
          "old": cfg["old"], "new": cfg["new"], "engine_args": cfg["engine_args"], "roles": roles(cfg),
          "first_role": FIRST_ROLE[mode], "verify_kv": cfg.get("verify_kv", False),
          # restart and KV checkpointing: the host-DRAM copy of the KV pool (shared memory, removed by upgrade.ckpt)
          "env": cfg.get("env", {}) | ({"VEER_KV_CKPT": f"/dev/shm/veer-kvckpt-{out.name}"} if mode == "ckpt" else {}),
          # every router-side option the config sets (a key missing here would be silently ignored)
          **{k: cfg[k] for k in ("fail_in_pause", "switch_policy",
                                 "switch_hold_s", "prepare_gate", "step_log", "pause_timeout_s", "new_env", "new_engine_args") if k in cfg}}
    (out / "router_config.json").write_text(json.dumps(rc, indent=1))
    proc = subprocess.Popen([ROOT / ".venv/bin/python", "-m", "veer.router", "--config", out / "router_config.json"],
                            cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(gpus(cfg))},  # scopes gpu_clean.sh
                            stdout=open(out / "router.log", "w"), stderr=subprocess.STDOUT)
    return proc, f"http://127.0.0.1:{port}"


async def wait_ready(url: str, proc: subprocess.Popen, timeout: float = 1800) -> None:
    deadline = time.time() + timeout
    async with aiohttp.ClientSession() as s:
        while time.time() < deadline:
            assert proc.poll() is None, "router exited; see router.log and driver logs"
            try:
                async with s.get(url + "/health") as r:
                    if r.status == 200:
                        return
            except aiohttp.ClientError:
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError("router not ready")


async def post(url: str, path: str, body: dict) -> dict:
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        async with s.post(url + path, json=body) as r:
            assert r.status == 200, f"{path}: HTTP {r.status} {await r.text()}"
            return await r.json()


def calibration_path(cfg: dict) -> Path:
    """The config's calibration file; `auto` = the newest vanilla calibration made for this config."""
    c = cfg["workload"]["calibration"]
    if "*" in c:  # a pattern: the newest calibration file it matches (date-independent configs)
        found = sorted(ROOT.glob(c))
        assert found, f"no calibration matches {c}; run bench.run --calibrate on that config first"
        return found[-1]
    if c != "auto":
        return ROOT / c
    found = sorted(ROOT.glob(f"results/*_{cfg['name']}_calibration-vanilla_0/calibration.json"))
    assert found, f"no calibration for {cfg['name']}; run bench.run --calibrate first"
    return found[-1]


def rate_of(cfg: dict, reqs: list[dict]) -> tuple[float, str | None]:
    """Requests/s: `load` × calibrated saturation tokens/s ÷ mean output tokens, or a fixed `rate`; and the
    calibration file used."""
    w = cfg["workload"]
    if "rate" in w:
        return w["rate"], None
    if w.get("closed"):  # agents, not a rate (agents_of)
        return 0.0, str(calibration_path(cfg).relative_to(ROOT))
    path = calibration_path(cfg)
    cal = json.loads(path.read_text())
    return w["load"] * cal["saturation_tok_s"] / (sum(r["max_tokens"] for r in reqs) / len(reqs)), str(path.relative_to(ROOT))


AGENT_STEPS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)  # fine enough that 30/50/80% map to distinct counts


def agents_of(cfg: dict) -> int:
    """Closed-loop workloads (`closed: true`, sessions): a fixed `agents`, or for a `load` the fewest agents whose
    measured throughput reaches load x the saturation throughput of the calibration curve (calibrate)."""
    w = cfg["workload"]
    if not w.get("closed"):
        return 0
    if "agents" in w:
        return w["agents"]
    cal = json.loads(calibration_path(cfg).read_text())
    return next(c[0] for c in cal["agents_curve"] if c[1] >= w["load"] * cal["saturation_tok_s"])


KNEE_TOL = 2.0  # the knee: median TTFT stays within 2x its value at the lowest load
KNEE_FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0)  # open-loop steps, x the burst rate


def _p99(xs: list[float]) -> float:
    return float(np.percentile(xs, 99)) if xs else math.inf


def _p50(xs: list[float]) -> float:
    return float(np.median(xs)) if xs else math.inf


def within_knee(x: dict, low: dict) -> bool:
    """The knee rule, from the TTFT curve only: median TTFT, over the step and over its late part (no growing queue),
    within KNEE_TOL x its value at the lowest load `low`. The median, not p99: at low load p99 TTFT is the longest
    prompts', and one step's p99 is noisy; a building queue moves the median by orders of magnitude. A closed loop
    has no late part."""
    return x["ttft_p50"] <= KNEE_TOL * low["ttft_p50"] and x.get("ttft_p50_late", 0.0) <= KNEE_TOL * low["ttft_p50"]


async def agent_curve(url: str, reqs: list[dict], seed: int, window: float = 120.0, ramp: float = 30.0,
                      knee_stop: bool = False, max_agents: int = 64) -> list[list]:
    """[agents, output tokens/s, p99 TPOT, median TTFT] of a closed loop of a agents, a = 1, 2, 3, 4, 6, ... until
    throughput falls (past the peak: with too many agents the KV pool thrashes), grows by less than 5% twice in a
    row, or (`knee_stop`, the knee sweep) the step is past the knee (within_knee against 1 agent). Each step replays
    the sessions from the first, the prefix cache cleared first (as knee_step: no prefix reuse across steps; none
    repeats within a step), for ramp + window seconds and counts the tokens and the calls finished in the last window.
    Agent k starts k s after the step, so `ramp` must exceed the largest step's agents to measure steady state
    (workload `curve_ramp_s`, `curve_window_s`; the default 30 s + 120 s understated DSv4 OpenSWE ~1.5x). A fixed
    slice of 4 sessions per agent ran out in 300 s steps. `max_agents` (workload `curve_max_agents`) ends the curve
    at a peak already known: both 30 s-ramp curves (DSv4, MoE OpenSWE) peaked at 32 agents."""
    curve = []
    for a in [a for a in AGENT_STEPS if a <= max_agents]:
        part = [{**r, "request_id": f"{r['request_id']}.a{a}"} for r in reqs]
        await post(url, "/reset_prefix_cache", {})
        t0 = time.time()
        recs = await loadgen.run(url, part, 0.0, seed, t0, [t0 + ramp + window], grace=0.0, agents=a)
        n = sum(k for r in recs for t, k in r.get("events", []) if t0 + ramp <= t < t0 + ramp + window)
        done = [r for r in recs if r.get("status") == "ok" and len(r["events"]) > 1 and t0 + ramp <= r["events"][-1][0] < t0 + ramp + window]
        curve.append([a, n / window, _p99([metrics._tpot(r) for r in done]), _p50([metrics._ttft(r) for r in done])])
        print(f"agents {a}: {n / window:.0f} output tok/s, p99 TPOT {1e3 * curve[-1][2]:.1f} ms, median TTFT "
              f"{curve[-1][3]:.2f} s ({len(done)} calls)", flush=True)
        if knee_stop and not within_knee(_agent_step(curve[-1]), _agent_step(curve[0])):
            break
        if len(curve) > 1 and curve[-1][1] < curve[-2][1]:
            break
        if len(curve) > 2 and curve[-1][1] < 1.05 * curve[-2][1] and curve[-2][1] < 1.05 * curve[-3][1]:
            break
    return curve


def _agent_step(c: list) -> dict:
    return {"tpot_p99": c[2], "ttft_p50": c[3]}


def agent_knee(curve: list[list]) -> int:
    """The most agents within the knee (within_knee against 1 agent), every smaller step too."""
    knee = curve[0][0]
    for c in curve:
        if not within_knee(_agent_step(c), _agent_step(curve[0])):
            break
        knee = c[0]
    if knee == curve[-1][0]:
        print(f"agent knee: median TTFT never passed {KNEE_TOL}x its 1-agent value (a closed loop does not queue); "
              f"knee = the curve's last step, {knee} agents", flush=True)
    return knee


async def knee_step(url: str, reqs: list[dict], rate: float, seed: int, step_s: float) -> dict:
    """One open-loop load step: Poisson arrivals at `rate` for `step_s` s, the prefix cache cleared first (steps
    reuse records; none repeats within a step). Of the requests sent after the first fifth (the ramp): median and
    p99 TTFT, over all of them and over those sent in the last 40% (a queue that builds up shows there first), and
    p99 TPOT. A request without a first token 30 s after the step's end counts as infinite."""
    assert rate * step_s * 1.3 < len(reqs), f"{len(reqs)} records cannot fill {step_s:.0f} s at {rate:.3f}/s without repeats"
    await post(url, "/reset_prefix_cache", {})
    t0 = time.time()
    recs = await loadgen.run(url, reqs, rate, seed, t0, [t0 + step_s], cut=30.0)
    bad = [r["status"] for r in recs if r["status"].startswith("error")]
    assert not bad, f"knee step at {rate:.3f}/s: {len(bad)} failed requests, e.g. {bad[0]}"
    warm, late = t0 + step_s / 5, t0 + 0.6 * step_s
    xs = [(r["t_send"], r["events"][0][0] - r["t_send"] if r["events"] else math.inf) for r in recs if r["t_send"] >= warm]
    tok = sum(k for r in recs for t, k in r["events"] if warm <= t < t0 + step_s)
    return {"rate": rate, "n": len(xs), "unstarted": sum(1 for _, x in xs if x == math.inf),
            "ttft_p50": _p50([x for _, x in xs]), "ttft_p50_late": _p50([x for t, x in xs if t >= late]),
            "ttft_p99": _p99([x for _, x in xs]), "ttft_p99_late": _p99([x for t, x in xs if t >= late]),
            "tpot_p99": _p99([metrics._tpot(r) for r in recs if r["t_send"] >= warm and len(r["events"]) > 1]),
            "tok_s": tok / (0.8 * step_s)}


async def knee_curve(url: str, reqs: list[dict], seed: int, rate0: float, step_s: float) -> tuple[float, list[dict]]:
    """The knee of an open-loop workload: steps at KNEE_FRACTIONS x `rate0` (the burst saturation rate, for scale)
    until a step is past the knee (within_knee against the lowest step); then two bisections between the last step
    within it and the first beyond. The knee is the highest rate within it."""
    curve = []
    within = lambda x: within_knee(x, curve[0])
    for f in KNEE_FRACTIONS:
        curve.append(await knee_step(url, reqs, f * rate0, seed, step_s))
        x = curve[-1]
        print(f"rate {x['rate']:.3f}/s: TTFT p50 {x['ttft_p50']:.2f} (late {x['ttft_p50_late']:.2f}) p99 {x['ttft_p99']:.2f} s, "
              f"p99 TPOT {1e3 * x['tpot_p99']:.1f} ms, {x['tok_s']:.0f} tok/s, {x['n']} requests, {x['unstarted']} unstarted", flush=True)
        if len(curve) > 1 and not within(x):
            break
    else:
        raise AssertionError(f"no knee up to {KNEE_FRACTIONS[-1]} x the burst rate {rate0:.3f}/s")
    assert len(curve) > 1, "the lowest step is already past the knee"
    lo, hi = curve[-2]["rate"], curve[-1]["rate"]
    for _ in range(2):
        curve.append(await knee_step(url, reqs, (lo + hi) / 2, seed, step_s))
        x = curve[-1]
        print(f"bisect {x['rate']:.3f}/s: TTFT p50 {x['ttft_p50']:.2f} (late {x['ttft_p50_late']:.2f}) s, p99 TPOT "
              f"{1e3 * x['tpot_p99']:.1f} ms -> "
              f"{'within' if within(x) else 'beyond'} the knee", flush=True)
        lo, hi = (x["rate"], hi) if within(x) else (lo, x["rate"])
    return lo, sorted(curve, key=lambda x: x["rate"])


async def live(url: str) -> tuple[int, int]:
    """Requests the router holds that are decoding (output tokens, not done), and the tokens of all its
    unfinished requests (prompt + output: their live KV, ignoring shared prefixes)."""
    async with aiohttp.ClientSession() as s, s.get(url + "/state") as r:
        reqs = [q for q in (await r.json())["reqs"] if not q["done"]]
    return sum(1 for q in reqs if q["out"]), sum(q["prompt"] + q["out"] for q in reqs)


async def one_run(cfg: dict, mode: str, seed: int) -> Path:
    t = cfg["timing"]
    out = ROOT / f"results/{datetime.date.today()}_{cfg['name']}-{mode}_{seed}"
    out.mkdir(parents=True)  # never mix two runs' files; delete a failed run's directory to redo it
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "mode": mode, "seed": seed}))
    (out / "manifest.json").write_text(json.dumps(manifest(cfg, seed), indent=1))
    clean(cfg)
    assert mode not in ("shadow", "shadow-nokv") or "num_gpu_blocks_override" in cfg["engine_args"], \
        "Veer needs a fixed KV pool (num_gpu_blocks_override) leaving room for the new release (README.md)"

    reqs = loadgen.make_requests(cfg["workload"], cfg["model"], cfg["workload"].get("n_requests", 4000), seed)
    rate, cal_path = rate_of(cfg, reqs)
    if cfg.get("cold_compile_cache"):  # an empty vLLM cache for this run: the new release compiles
        cfg = {**cfg, "env": {**cfg.get("env", {}), "VLLM_CACHE_ROOT": str(out / "vllm_cache")}}
    sampler = Sampler(gpus(cfg))
    sampler.start()
    keepers = start_keepers(cfg, out) if FIRST_ROLE[mode] != "vanilla" else []
    router, url = start_router(cfg, mode, out)
    try:
        await wait_ready(url, router)
        t0 = time.time()

        until = [t0 + t["trigger"] + t.get("max_wait", 0) + t["after"]]  # moved to the actual trigger + after
        switched = [0.0]
        if "after_upgrade" in t:  # open until `after_upgrade` s after the upgrade ends (Veer may switch late)
            until[0] = math.inf

        async def trigger() -> dict:
            """At `trigger` s, or later once at least `min_in_flight` requests are decoding and live KV fills
            `min_live_frac` of the pool (a KV-saturated switch). After `max_wait` s it triggers
            anyway and records why (`trigger_fallback`); the actual trigger time goes to timeline.json.
            With `prepare_at`, shadow modes launch the new release at that time (the release event) and the
            trigger above only switches (`manual_switch`)."""
            prepared = None
            if "prepare_at" in t and mode.startswith("shadow"):
                await asyncio.sleep(t0 + t["prepare_at"] - time.time())
                prepared = asyncio.create_task(post(url, "/upgrade", {"mode": mode, "manual_switch": True}))
            if prepared is not None and t.get("switch_when_prepared"):  # switch as soon as the new release is ready
                while not any('"prepared"' in l for l in (out / "router_phases.jsonl").read_text().splitlines()):
                    assert not prepared.done(), f"upgrade ended before preparing: {prepared.result()}"
                    await asyncio.sleep(0.1)
            else:
                await asyncio.sleep(max(0.0, t0 + t["trigger"] - time.time()))
            pool = cfg["engine_args"].get("num_gpu_blocks_override", 0) * cfg["engine_args"]["block_size"]
            fallback = None
            while True:
                n, tokens = await live(url)
                if n >= t.get("min_in_flight", 0) and tokens >= t.get("min_live_frac", 0) * pool:
                    break
                if time.time() >= t0 + t["trigger"] + t.get("max_wait", 0):
                    fallback = f"{n} decoding, live KV {tokens / max(pool, 1):.2f} of the pool after max_wait"
                    print(f"trigger_fallback: {fallback}", flush=True)
                    break
                await asyncio.sleep(0.2)
            switched[0] = time.time()
            if "after_upgrade" not in t:
                until[0] = switched[0] + t["after"]
            (out / "timeline.json").write_text(json.dumps({"t0": t0, "trigger": time.time(), "rate": rate, "agents": agents_of(cfg),
                                                              "calibration": cal_path, "decoding": n,
                                                              "live_frac": tokens / max(pool, 1), "trigger_fallback": fallback}))
            if prepared is None:
                return await post(url, "/upgrade", {"mode": mode})
            while not any('"prepared"' in l for l in (out / "router_phases.jsonl").read_text().splitlines()):
                assert not prepared.done(), f"upgrade ended before preparing: {prepared.result()}"
                await asyncio.sleep(0.1)  # not ready yet: the switch waits for the prepared release
            await post(url, "/switch", {})
            return await prepared

        async def upgrade_window() -> dict:
            """The upgrade; with `after_upgrade`, the window then closes that long after it ended (a drain can
            outlast `after`), and no earlier than `after` s after the switch. No upgrade (`steady`): `steady_after` s
            after the trigger, so that the reference covers the other methods' windows."""
            try:
                return await trigger()
            finally:
                if "after_upgrade" in t:
                    after = t.get("steady_after", t["after"]) if mode == "steady" else t["after"]
                    until[0] = max(switched[0] + after, time.time() + t["after_upgrade"])

        records, upgrade = await asyncio.gather(
            loadgen.run(url, reqs, rate, seed, t0, until, agents=agents_of(cfg), cut=t.get("cut")), upgrade_window())
    finally:
        try:
            await post(url, "/shutdown", {})
        except aiohttp.ClientError:
            pass
        router.wait(60)
        stop(keepers)
        sampler.stop.set()
        sampler.join()
        shutil.rmtree(out / "vllm_cache", ignore_errors=True)  # compiled artifacts of a cold-cache run
    for r in records:  # 0.1 ms resolution; gzip keeps the raw per-token log small enough for git
        r["t_send"] = round(r["t_send"], 4)
        r["events"] = [[round(t, 4), n] for t, n in r["events"]]
    with gzip.open(out / "loadgen.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
    with open(out / "nvml.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in sampler.rows)
    summary = metrics.summarize(out)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    plot.run_figures(out)
    failed = summary["n_failed"]
    print(f"{out.name}: upgrade {upgrade['seconds']:.1f} s, service gap {summary['service_gap_s']:.2f} s, "
          f"{summary['n_requests']} requests, {failed} failed", flush=True)
    if failed:  # reported, not fatal: the remaining modes still run, and main() exits non-zero at the end
        print(f"FAILED REQUESTS: {failed} in {out.name}; see {out / 'loadgen.jsonl.gz'}", flush=True)
    return out


async def calibrate(cfg: dict, mode: str, seed: int, knee_sweep: bool = False) -> None:
    """Saturation throughput of the engine serving before the trigger in `mode` (vanilla or keeper);
    `seed` picks the request sample, so seeds also serve as repeats. Loads are fractions of it. With `knee_sweep`,
    also the TTFT-load curve (knee_curve / agent_knee; measured, not used for loads)."""
    out = ROOT / f"results/{datetime.date.today()}_{cfg['name']}_calibration-{FIRST_ROLE[mode]}_{seed}"
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(manifest(cfg, seed), indent=1))
    clean(cfg)
    w = cfg["workload"]
    n_burst = w.get("calibration_requests", 512)
    reqs = loadgen.make_requests(w, cfg["model"], w["n_requests"] if knee_sweep and not w.get("closed") else n_burst, seed)
    keepers = start_keepers(cfg, out) if FIRST_ROLE[mode] != "vanilla" else []
    router, url = start_router(cfg, mode, out)
    try:
        await wait_ready(url, router)
        if w.get("closed"):  # sessions: closed loops of agents; the knee is in p99 TPOT
            curve = await agent_curve(url, reqs, seed, w.get("curve_window_s", 120.0), w.get("curve_ramp_s", 30.0),
                                      knee_stop=knee_sweep, max_agents=w.get("curve_max_agents", 64))
            sat = max(c[1] for c in curve)
            knee = None if not knee_sweep else {"agents": agent_knee(curve), "basis": f"median TTFT within {KNEE_TOL}x its 1-agent value",
                    "tpot_p99_floor_s": curve[0][2], "ttft_p50_floor_s": curve[0][3]}
        else:  # the burst saturation sets the scale of the sweep; the knee is in p99 TTFT
            await loadgen.saturate(url, reqs[:32])  # warm-up
            sat = await loadgen.saturate(url, reqs[:n_burst])
            knee = None
        if knee_sweep and not w.get("closed"):
            m = sum(r["max_tokens"] for r in reqs) / len(reqs)
            rate, curve = await knee_curve(url, reqs, seed, sat / m, w.get("knee_step_s", 300.0))
            knee = {"rate": rate, "basis": f"median TTFT (whole step and its late 40%) within {KNEE_TOL}x its value at "
                    f"the lowest step", "ttft_p50_floor_s": curve[0]["ttft_p50"],
                    "tpot_p99_floor_s": curve[0]["tpot_p99"], "step_s": w.get("knee_step_s", 300.0), "curve": curve}
    finally:
        await post(url, "/shutdown", {})
        router.wait(60)
        stop(keepers)
    cal = {"saturation_tok_s": sat, "release": cfg["old"], "role": FIRST_ROLE[mode], "model": cfg["model_id"],
           "requests": len(reqs)} | ({"knee": knee} if knee else {}) | ({"agents_curve": curve} if w.get("closed") else {})
    (out / "calibration.json").write_text(json.dumps(cal, indent=1))
    print(f"saturation: {sat:.0f} output tok/s" + (f"; knee: {knee.get('rate', knee.get('agents'))}" if knee else "")
          + f" -> {out / 'calibration.json'}")


async def standing(cfg: dict, mode: str, streams: list[int], seed: int, duration: float = 120) -> None:
    """Standing cost: closed-loop throughput and median TPOT of the engine serving before the
    trigger in `mode` (vanilla or keeper-backed) at each stream count, no upgrade."""
    out = ROOT / f"results/{datetime.date.today()}_{cfg['name']}_standing-{FIRST_ROLE[mode]}_{seed}"
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(manifest(cfg, seed), indent=1))
    clean(cfg)
    reqs = loadgen.make_requests(cfg["workload"], cfg["model"], cfg["workload"].get("n_requests", 4000), seed)
    keepers = start_keepers(cfg, out) if FIRST_ROLE[mode] != "vanilla" else []
    router, url = start_router(cfg, mode, out)
    rows = []
    try:
        await wait_ready(url, router)
        await loadgen.saturate(url, reqs[-32:])  # warm-up, requests not reused below
        for n in streams:
            rows.append({**await loadgen.closed(url, reqs[:-32], n, duration), "role": FIRST_ROLE[mode]})
            print(rows[-1], flush=True)
    finally:
        await post(url, "/shutdown", {})
        router.wait(60)
        stop(keepers)
    (out / "standing.json").write_text(json.dumps(rows, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--modes", help="comma-separated; default: the config's `modes`")
    p.add_argument("--seeds", help="comma-separated; default: the config's `seeds`")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--knee-sweep", action="store_true", help="with --calibrate: also the TTFT-load curve (~1 h per trace)")
    p.add_argument("--streams", help="standing cost: comma-separated closed-loop stream counts (no upgrade)")
    p.add_argument("--gpu", help="override the config's GPUs: comma-separated UUIDs, one per TP rank")
    p.add_argument("--port-base", type=int, help="override the config's port_base")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.gpu:
        cfg.pop("gpu", None)
        cfg["gpus"] = a.gpu.split(",")
    if a.port_base is not None:
        cfg["port_base"] = a.port_base
    if a.streams:
        for mode in (a.modes or "steady").split(","):
            for seed in map(int, a.seeds.split(",")) if a.seeds else [0]:
                asyncio.run(standing(cfg, mode, [int(n) for n in a.streams.split(",")], seed))
        return
    if a.calibrate:
        for mode in (a.modes or "drain").split(","):
            for seed in map(int, a.seeds.split(",")) if a.seeds else [0]:
                asyncio.run(calibrate(cfg, mode, seed, a.knee_sweep))
        return
    failed = []
    for mode in a.modes.split(",") if a.modes else cfg["modes"]:
        for seed in map(int, a.seeds.split(",")) if a.seeds else cfg["seeds"]:
            out = asyncio.run(one_run(cfg, mode, seed))
            if json.loads((out / "summary.json").read_text())["n_failed"]:
                failed.append(out.name)
    assert not failed, f"runs with failed client requests: {failed}"


if __name__ == "__main__":
    main()
