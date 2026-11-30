"""One moved request per run, with or without light background load.

    python -m bench.pause configs/exp/<name>.yaml [--modes shadow,cold,...] [--contexts 1024,...] [--seeds 0,1,2]
                          [--residuals 128,1024,...] [--load 1.5]

For each mode, context, residual and seed: start the old engine, optionally send short background requests
(`--load` per second, random 256-1K-token prompts, 64-256 output tokens), send one long request of `context`
random tokens (greedy) and switch once it has 64 tokens. Without `--residuals` the long request has 2048
output tokens and the upgrade is triggered at the switch (the new engine prepares while it decodes). With a
residual R it has 64 + R tokens; `--burst N` sends an N-token prompt at the switch; shadow modes then prepare first (`manual_switch`) and switch at 64 tokens,
so R tokens remain at the switch in every mode. Mode `reference` runs without an
upgrade; other modes' tokens are compared with it.
Per run: the long request's client-visible pause (largest gap after the trigger), its handover gap (the gap
spanning the router's `released` phase), retirement (switch -> old engine gone, preparation excluded), the
residual measured at the switch and peak GPU memory above the pre-trigger level. A moving mode whose
request was not in flight at the release fails. Writes results/<date>_<name>-pause/<mode>_<context>[_r<R>]_<seed>/
(logs, events.json with token ids, background.jsonl, nvml.jsonl) and summary_*.json (one row per run).
"""

import argparse
import asyncio
import datetime
import json
import random
import time
from pathlib import Path

import aiohttp
import yaml

from bench import loadgen
from bench.run import FIRST_ROLE, ROOT, Sampler, clean, post, start_keepers, start_router, stop, wait_ready
from veer.router import gpus
from veer.upgrade import _keeper_one

OUTPUT, AT = 2048, 64  # without a residual: long enough to be still decoding when a shadow engine is ready (about 21 s)
MOVES = {"shadow", "shadow-nokv", "cold", "restart"}  # modes that continue the request on the new release


def _phases(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out / "router_phases.jsonl").read_text().splitlines()]


async def one(cfg: dict, mode: str, context: int, seed: int, out: Path, residual: int | None = None,
              load: float = 0.0, burst: int = 0) -> dict:
    out.mkdir(parents=True)
    clean(cfg)
    sampler = Sampler(gpus(cfg))
    sampler.start()
    keepers = start_keepers(cfg, out) if FIRST_ROLE[mode.replace("reference", "steady")] != "vanilla" else []
    router, url = start_router(cfg, mode.replace("reference", "steady"), out)
    events: list[tuple[float, int]] = []
    background: list[dict] = []
    manual = residual is not None and mode.startswith("shadow")
    burst_task: list[asyncio.Task] = []
    t_trigger = None
    try:
        await wait_ready(url, router)
        rng = random.Random(seed)
        req = {"request_id": "p0", "prompt_token_ids": [rng.randrange(1000, 100_000) for _ in range(context)],
               "max_tokens": OUTPUT if residual is None else AT + residual, "temperature": 0.0, "ignore_eos": True}
        done = asyncio.Event()

        async def short_load(session: aiohttp.ClientSession) -> None:
            tasks, i = [], 0
            while not done.is_set():
                q = {"request_id": f"b{i}", "prompt_token_ids": [rng.randrange(1000, 100_000) for _ in range(rng.randint(256, 1024))],
                     "max_tokens": rng.randint(64, 256), "temperature": 0.0, "ignore_eos": True}
                background.append({})
                tasks.append(asyncio.create_task(loadgen.send(session, url, q, background[-1])))
                i += 1
                await asyncio.sleep(rng.expovariate(load))
            await asyncio.gather(*tasks)

        async def generate(session: aiohttp.ClientSession) -> None:
            async with session.post(url + "/generate", json=req) as r:
                async for line in r.content:
                    events.extend((time.time(), t) for t in json.loads(line).get("t", []))
            done.set()

        async def switch(session: aiohttp.ClientSession) -> None:
            nonlocal t_trigger
            while len(events) < AT:
                await asyncio.sleep(0.005)
            t_trigger = time.time()
            if mode.startswith("reference"):
                return
            burst_req = {"request_id": "burst", "max_tokens": 16, "temperature": 0.0, "ignore_eos": True,
                         "prompt_token_ids": [rng.randrange(1000, 100_000) for _ in range(burst)]}
            if manual:
                await post(url, "/switch", {})  # the router holds arrivals from here until the release
                if burst:  # a long prompt arriving during the pause: its prefill lands on the new release
                    background.append({})
                    burst_task.append(asyncio.create_task(loadgen.send(session, url, burst_req, background[-1])))
                await upgrade
            else:
                await post(url, "/upgrade", {"mode": mode})

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                         connector=aiohttp.TCPConnector(limit=0)) as session:
            bg = asyncio.create_task(short_load(session)) if load else None
            if manual:  # the release event: prepare the new engine first, switch later
                upgrade = asyncio.create_task(post(url, "/upgrade", {"mode": mode, "manual_switch": True}))
                while not any(p["phase"] == "prepared" for p in _phases(out)):
                    assert not upgrade.done(), f"{mode}: upgrade ended before preparing: {upgrade.result()}"
                    await asyncio.sleep(0.1)
            await asyncio.gather(generate(session), switch(session))
            await asyncio.gather(*burst_task)
            if bg:
                await bg
        if keepers:  # keeper-held memory per tag, while the engine still runs (attributes keeper-backed memory)
            held = {g: _keeper_one(g, "stats") for g in gpus(cfg)}
            (out / "keeper_stats.json").write_text(json.dumps(held, indent=1))
    finally:
        await post(url, "/shutdown", {})
        router.wait(60)
        stop(keepers)
        sampler.stop.set()
        sampler.join()
    times = [t for t, _ in events]
    assert len(events) == req["max_tokens"], f"{mode} {context}: {len(events)} of {req['max_tokens']} tokens"
    bad = [b["status"] for b in background if b["status"] != "ok"]
    assert not bad, f"{mode} {context}: background requests failed: {bad[:3]}"
    (out / "events.json").write_text(json.dumps({"t_trigger": t_trigger, "events": times, "tokens": [k for _, k in events]}))
    with open(out / "background.jsonl", "w") as f:
        f.writelines(json.dumps(b) + "\n" for b in background)
    with open(out / "nvml.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in sampler.rows)
    row = {"mode": mode, "context": context, "residual": residual, "load": load, "burst": burst, "seed": seed, "dir": out.name}
    if mode.startswith("reference"):  # reference-keeper: an uninterrupted keeper-backed run
        return row
    ph = _phases(out)
    first = lambda name: next((p["t"] for p in ph if p["phase"] == name), None)
    hold, killed = first("hold"), first("old_killed")
    handover = None
    if mode in MOVES:
        released = [p["t"] for p in ph if p["phase"] == "released"][-1]
        assert times[0] < released < times[-1], f"{mode} {context}: the request was not in flight at the release"
        handover = min(t for t in times if t > released) - max(t for t in times if t <= released)
    before = [s["used_mib"] for s in sampler.rows if s["t"] < t_trigger]
    during = [s["used_mib"] for s in sampler.rows if s["t"] >= t_trigger]
    return {**row, "pause_s": max(b - a for a, b in zip(times, times[1:]) if b > t_trigger), "handover_gap_s": handover,
            "retirement_s": killed - hold if hold and killed else None,
            "residual_at_switch": sum(1 for t in times if t > hold) if hold else None,
            "peak_extra_mib": max(during) - before[-1] if before and during else None,
            "fallbacks": [f"{p['to']}: {p['reason']}" for p in ph if p["phase"] == "fallback"]}


def compare(out: Path, rows: list[dict]) -> None:
    """Each run's tokens against the reference run of the same context, residual and seed."""
    tokens = lambda r: json.loads((out / r["dir"] / "events.json").read_text())["tokens"]
    refs = {(r["context"], r["residual"], r["seed"]): tokens(r) for r in rows if r["mode"] == "reference"}
    for r in rows:
        ref = refs.get((r["context"], r["residual"], r["seed"]))
        if r["mode"] != "reference" and ref is not None:
            mine = tokens(r)
            r["identical"] = mine == ref
            r["first_divergence"] = next((i for i, (a, b) in enumerate(zip(mine, ref)) if a != b), None)


async def main(cfg: dict, modes: list[str], contexts: list[int], seeds: list[int], residuals: list,
               load: float, burst: int) -> None:
    out = ROOT / f"results/{datetime.date.today()}_{cfg['name']}-pause"
    tag = "_".join(["-".join(modes), "-".join(map(str, contexts))] + (["r" + "-".join(map(str, residuals))] if residuals[0] else []))
    assert not {"shadow", "shadow-nokv"} & set(modes) or "num_gpu_blocks_override" in cfg["engine_args"], \
        "Veer needs a fixed KV pool (num_gpu_blocks_override) leaving room for the new release (README.md)"
    rows = []
    for context in contexts:
        for residual in residuals:
            for mode in modes:
                for seed in seeds:
                    name = f"{mode}_{context}" + (f"_r{residual}" if residual is not None else "") + f"_{seed}"
                    rows.append(await one(cfg, mode, context, seed, out / name, residual, load, burst))
                    print(rows[-1], flush=True)
                    compare(out, rows)
                    # one summary per process: several processes may run disjoint sets in parallel on other GPUs
                    (out / f"summary_{tag}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--modes", default="shadow,cold,restart")
    p.add_argument("--contexts", default="1024,4096,16384,32768")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--residuals", help="comma-separated residuals at the switch (tokens); default: none (E1)")
    p.add_argument("--output", type=int, default=OUTPUT,
                   help="output tokens without a residual; must outlast the new engine's start (32B at TP=4: 6000)")
    p.add_argument("--load", type=float, default=0.0, help="short background requests per second")
    p.add_argument("--burst", type=int, default=0, help="a prompt of this many tokens arrives at the switch")
    p.add_argument("--gpu", help="override the config's GPUs (comma-separated UUIDs)")
    p.add_argument("--port-base", type=int)
    a = p.parse_args()
    OUTPUT = a.output
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.gpu:
        cfg["gpus"] = a.gpu.split(",")
    if a.port_base:
        cfg["port_base"] = a.port_base
    asyncio.run(main(cfg, a.modes.split(","), [int(c) for c in a.contexts.split(",")], [int(s) for s in a.seeds.split(",")],
                     [int(r) for r in a.residuals.split(",")] if a.residuals else [None], a.load, a.burst))
