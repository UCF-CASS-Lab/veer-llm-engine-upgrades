"""Run from the Veer checkout inside a single-B200 Slurm allocation."""
import asyncio
import contextlib
import itertools
import json
import os
import random
import statistics
import time
from collections import deque
from pathlib import Path

import aiohttp
from bench.run import start_keepers, start_router, stop, wait_ready

OLD, NEW = "0.30.0", "0.31.0"
JOB = os.environ["SLURM_JOB_ID"]
OUT = Path("results") / ("veer-demo-" + JOB)
OUT.mkdir(mode=0o700)
GPU = os.environ["VEER_DEMO_GPU"]
CONFIG = {
    "old": OLD, "new": NEW, "port_base": 18000 + int(JOB) % 16000, "gpus": [GPU],
    "engine_args": {"model": "assets/gpt-oss-120b", "moe_backend": "flashinfer_trtllm",
                    "enforce_eager": True, "block_size": 16, "num_gpu_blocks_override": 512,
                    "gpu_memory_utilization": 0.85, "max_model_len": 2048, "max_num_seqs": 8},
    "roles": {"attach": {"engine_args": {"gpu_memory_utilization": 0.01}}},
    # Kernel search can occupy a whole paced GPU turn while the source is paused.
    "new_engine_args": {"enable_flashinfer_autotune": False},
}


class Metrics:
    def __init__(self):
        self.tokens, self.first, self.gaps = deque(), deque(), deque()
        self.done = self.failed = self.active = self.total = 0
        self.start = time.monotonic()
        self.last_delivery = None
        self.upgrade_last_delivery = None
        self.upgrade_max_gap = 0.0

    def observe_upgrade_gap(self, now):
        if self.upgrade_last_delivery is not None:
            self.upgrade_max_gap = max(self.upgrade_max_gap, now - self.upgrade_last_delivery)

    def sample(self):
        now = time.monotonic()
        for series, window in ((self.tokens, 5), (self.first, 30), (self.gaps, 30)):
            while series and series[0][0] < now - window:
                series.popleft()
        def median(q):
            return round(statistics.median(v for _, v in q), 1) if q else None
        rate = sum(v for _, v in self.tokens) / min(5, max(0.001, now - self.start))
        return dict(rate=round(rate, 1), ttft=median(self.first), tbt=median(self.gaps),
                    completed=self.done, failed=self.failed, active=self.active, tokens=self.total)


async def traffic(client, url, metrics, worker):
    rng = random.Random(worker)
    for seq in itertools.count():
        payload = dict(request_id=f"demo-{worker}-{seq}", prompt_token_ids=rng.choices(range(1000, 24000), k=64),
                       max_tokens=128, temperature=0, ignore_eos=True)
        start = time.monotonic()
        previous = None
        count = 0
        done = False
        metrics.active += 1
        try:
            async with client.post(url + "/generate", json=payload, timeout=aiohttp.ClientTimeout(total=180)) as response:
                response.raise_for_status()
                async for line in response.content:
                    message = json.loads(line)
                    n = len(message.get("t", []))
                    if n:
                        now = time.monotonic()
                        metrics.last_delivery = now
                        if metrics.upgrade_last_delivery is not None:
                            metrics.observe_upgrade_gap(now)
                            metrics.upgrade_last_delivery = now
                        if previous is None:
                            metrics.first.append((now, (now - start) * 1000))
                        else:
                            metrics.gaps.extend([(now, (now - previous) * 1000 / n)] * n)
                        metrics.tokens.append((now, n))
                        metrics.total += n
                        count += n
                        previous = now
                    done |= bool(message.get("done"))
            if not done or count != payload["max_tokens"]:
                raise ValueError("incomplete token stream")
            metrics.done += 1
        except (aiohttp.ClientError, ValueError, TimeoutError) as exc:
            print("Generation failed:", repr(exc), flush=True)
            metrics.failed += 1
        finally:
            metrics.active -= 1
        await asyncio.sleep(0.25)


PHASES = {
    "router_ready": "Router ready", "trigger": "Preparing target engine",
    "new_ready": "Target engine ready", "hold": "Switching traffic",
    "injected": "In-flight requests transferred", "released": "Traffic released",
    "old_detached": "Source engine detached", "upgrade_done": "Upgrade finished",
    "fallback": "Fallback", "rollback": "Rolled back",
}


async def run():
    metrics = Metrics()
    history, events = deque(maxlen=120), deque(maxlen=40)
    stage, error, version = "Starting", None, None
    ready = requested = degraded = False
    cursor = 0
    tasks, keepers = [], []
    router = None
    def publish():
        state = dict(job=JOB, node=os.uname().nodename, time=time.time(), version=version,
                     target=NEW, stage=stage, error=error, ready=ready and not requested and version == OLD,
                     history=list(history), events=list(events), **metrics.sample())
        tmp = OUT / "state.tmp"
        tmp.write_text(json.dumps(state))
        tmp.replace(OUT / "state.json")
    publish()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as client:
        try:
            keepers = await asyncio.to_thread(start_keepers, CONFIG, OUT)
            router, url = start_router(CONFIG, "shadow", OUT)
            startup = asyncio.create_task(wait_ready(url, router))
            tasks.append(startup)
            while not startup.done():
                publish()
                await asyncio.sleep(1)
            await startup
            tasks.extend(asyncio.create_task(traffic(client, url, metrics, i)) for i in range(3))
            stage = "Serving"
            action = None
            tokens_at_response = response_at = 0
            while True:
                if router.poll() is not None:
                    raise RuntimeError("Router exited. See router.log.")
                try:
                    async with client.get(url + "/state", timeout=aiohttp.ClientTimeout(total=2)) as r:
                        r.raise_for_status()
                        version = (await r.json())["serving_version"]
                    ready = bool(version) and metrics.done > 0
                except (aiohttp.ClientError, TimeoutError):
                    ready, version = False, None
                with (OUT / "router_phases.jsonl").open() as log:
                    log.seek(cursor)
                    for line in log:
                        event = json.loads(line)
                        phase = event["phase"]
                        if phase not in PHASES:
                            continue
                        detail = event.get("reason", "")
                        if phase == "injected":
                            detail = f"{event.get('records', 0)} requests"
                        if phase == "released" and "pause_s" in event:
                            detail = f"{1000 * event['pause_s']:.1f} ms handoff pause"
                        events.append(dict(t=event["t"], label=PHASES[phase], detail=detail))
                        if phase in ("fallback", "rollback"):
                            degraded, stage, error = True, PHASES[phase], event.get("reason")
                        elif not degraded:
                            stage = {"trigger": "Preparing", "hold": "Switching",
                                     "released": "Switched", "upgrade_done": "Serving"}.get(phase, stage)
                    cursor = log.tell()
                if not requested and (OUT / "upgrade.request").exists() and ready and version == OLD:
                    requested = True
                    stage = "Preparing"
                    async def upgrade():
                        nonlocal tokens_at_response, response_at
                        metrics.upgrade_last_delivery = metrics.last_delivery
                        try:
                            async with client.post(url + "/upgrade", json={"mode": "shadow"}) as response:
                                response.raise_for_status()
                                await response.json()
                        finally:
                            tokens_at_response = metrics.total
                            response_at = time.monotonic()
                            metrics.observe_upgrade_gap(response_at)
                    action = asyncio.create_task(upgrade())
                    tasks.append(action)
                if action and action.done() and (
                    action.exception() or (version == NEW and metrics.total > tokens_at_response)
                    or time.monotonic() - response_at >= 5
                ):
                    try:
                        action.result()
                    except Exception as exc:
                        error, stage, degraded = str(exc), "Upgrade failed", True
                    if metrics.total == tokens_at_response:
                        metrics.observe_upgrade_gap(time.monotonic())
                    gap = metrics.upgrade_max_gap
                    metrics.upgrade_last_delivery = None
                    events.append(dict(t=time.time(), label="Longest gap in token delivery",
                                       detail=f"{gap:.3f} s during upgrade"))
                    (OUT / "upgrade_delivery.json").write_text(json.dumps({
                        "max_aggregate_token_gap_s": gap, "stage": stage, "error": error,
                        "failed_requests_so_far": metrics.failed, "serving_version": version,
                    }, indent=2))
                    action = None
                now = time.time()
                history.append([now, metrics.sample()["rate"], version])
                publish()
                await asyncio.sleep(1)
        except Exception as exc:
            stage, error = "Failed", str(exc)
            raise
        finally:
            ready, version = False, None
            if stage != "Failed":
                stage = "Stopped"
            publish()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if router and router.poll() is None:
                with contextlib.suppress(Exception):
                    async with client.post(url + "/shutdown", timeout=aiohttp.ClientTimeout(total=4)):
                        pass
                if router.poll() is None:
                    router.terminate()
            await asyncio.to_thread(stop, keepers)


if __name__ == "__main__":
    asyncio.run(run())
