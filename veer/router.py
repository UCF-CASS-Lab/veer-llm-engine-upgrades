"""Router: the token-level API clients use. Runs in the tools env.

    .venv/bin/python -m veer.router --config <run_config.json>

It records every request's prompt, emitted tokens and sampling parameters, so any request can continue
on another engine: a *continuation* is prompt + outputs so far with the remaining token budget. Upgrade
modes (veer/upgrade.py) drive it through `hold()`, `interrupt()`, `continue_all()` and `release()`.

Client API: POST /generate {request_id, prompt_token_ids, max_tokens, temperature, seed, ignore_eos}
-> NDJSON stream of {"t": [token ids]}, ending with {"done": true}. POST /upgrade {"mode"} runs an
upgrade and returns its phase timestamps. POST /shutdown kills the engines and exits.
Logs: <log_dir>/router_phases.jsonl, continuations.jsonl, driver_<n>_<version>.log.
"""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
import yaml
from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
STREAM_ERRORS = (aiohttp.ClientError, ConnectionError, asyncio.IncompleteReadError)


class StreamControlError(Exception):
    """A control call failed after stream output may already have reached the client."""


def gpus(c: dict) -> list[str]:
    """A run's GPU UUIDs, one per tensor-parallel rank (`gpus`; older configs name one `gpu`)."""
    return c["gpus"] if "gpus" in c else [c["gpu"]]


def visible(c: dict, version: str) -> dict:
    """An engine's CUDA_VISIBLE_DEVICES."""
    ids = gpus(c)
    if tuple(int(x) for x in version.split(".")[:2]) >= (0, 24):
        return {"CUDA_VISIBLE_DEVICES": ",".join(ids)}
    rows = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.splitlines()
    index = {u: i for i, u in (r.split(", ") for r in rows)}
    return {"CUDA_VISIBLE_DEVICES": ",".join(index.get(u, u) for u in ids), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}


def target_args(c: dict, role: str, pool: dict | None = None, *, new_engine: bool = True, **overrides) -> dict:
    """The same effective role arguments for launch and pre-handoff validation."""
    spec = c.get("roles", {}).get(role, c.get("roles", {}).get("attach", {}) if role == "attach-translate" else {})
    args = {**c["engine_args"], **(pool or {}), **spec.get("engine_args", {}),
            **(c.get("new_engine_args", {}) if new_engine else {}), **overrides}
    if role == "attach-translate":
        args.update(worker_cls="veer.vllm_adapter.worker.VeerWorker", load_format="veer")
    return args


class Engine:
    """One driver process (one vLLM instance of one release) and its HTTP client."""

    def __init__(self, version: str, port: int, engine_args: dict, env: dict, log: Path, step_log: bool = False):
        self.rpc_timeout = float(env.get("VEER_PAUSE_TIMEOUT_S", "60"))
        self.version, self.port, self.url, self.log = version, port, f"http://127.0.0.1:{port}", log
        python = ROOT / yaml.safe_load((ROOT / "configs/envs.yaml").read_text())[version] / "bin/python"
        steps = ["--step-log", str(log.with_suffix(".steps.jsonl"))] if step_log else []
        self.proc = subprocess.Popen(
            [python, "-m", "veer.driver", "--port", str(port), "--engine-args", json.dumps(engine_args), *steps],
            cwd=ROOT, env={**os.environ, "PATH": f"{python.parent}:{os.environ.get('PATH', '')}", **env},
            stdout=open(log, "w"), stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group: kill() takes the engine core and workers too
        )
        # limit=0: aiohttp's default of 100 connections would queue the 101st stream, and control calls
        # (the freeze) behind it
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=None),
                                             connector=aiohttp.TCPConnector(limit=0))

    async def wait_ready(self, timeout: float = 900) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            assert self.proc.poll() is None, f"driver {self.version} exited with {self.proc.returncode}"
            try:
                async with self.session.get(self.url + "/health") as r:
                    if r.status == 200:
                        return
            except STREAM_ERRORS:
                pass
            await asyncio.sleep(0.2)
        raise TimeoutError(f"driver {self.version} not ready after {timeout} s")

    async def call(self, kind: str, method: str, *args):
        """kind = "utility" (engine core) or "rpc" (all workers)."""
        async with self.session.post(f"{self.url}/{kind}/{method}", json={"args": list(args)},
                                     timeout=aiohttp.ClientTimeout(total=self.rpc_timeout)) as r:
            assert r.status == 200, f"{kind} {method} on {self.version}: HTTP {r.status} {await r.text()}"
            return (await r.json())["result"]

    async def healthy(self) -> bool:
        try:
            async with self.session.get(self.url + "/health",
                                        timeout=aiohttp.ClientTimeout(total=self.rpc_timeout)) as response:
                return response.status == 200
        except Exception:
            return False

    async def kill(self) -> None:
        """SIGKILL the driver's whole process group and wait until every member is gone: the engine
        core frees its GPU memory only when it exits, and a new engine's memory check must see that."""
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await asyncio.to_thread(self.proc.wait)
        while True:
            try:
                os.killpg(self.proc.pid, 0)
            except ProcessLookupError:
                break
            await asyncio.sleep(0.01)
        await self.session.close()


@dataclass
class Req:
    id: str
    prompt: list[int]
    max_tokens: int
    temperature: float
    seed: int | None
    ignore_eos: bool
    resp: web.StreamResponse
    out: list[int] = field(default_factory=list)
    done: bool = False
    attempt: int = 0
    task: asyncio.Task | None = None  # the current engine stream
    interrupted: bool = False
    top_p: float = 1.0
    top_k: int = 0  # vLLM: 0 disables
    t_arrive: float = field(default_factory=time.time)
    t_last: float = 0.0  # when its last tokens reached the client

    def body(self) -> dict:
        """The (continuation) request for an engine: prompt + outputs so far, remaining budget."""
        seed = None if self.seed is None else (self.seed * 1_000_003 + len(self.out)) % 2**31
        return {"request_id": f"{self.id}#{self.attempt}", "prompt_token_ids": self.prompt + self.out,
                "max_tokens": self.max_tokens - len(self.out), "temperature": self.temperature,
                "seed": seed, "ignore_eos": self.ignore_eos, "top_p": self.top_p, "top_k": self.top_k}

    async def emit(self, tokens: list[int]) -> None:
        self.out += tokens
        delivery = asyncio.create_task(self.resp.write((json.dumps({"t": tokens}) + "\n").encode()))
        self.delivery = delivery
        try:
            await asyncio.shield(delivery)
        except asyncio.CancelledError:
            await delivery
            raise


class Router:
    def __init__(self, config: dict):
        self.config = config
        self.log_dir = Path(config["log_dir"])
        self.engine: Engine | None = None
        self.reqs: dict[str, Req] = {}
        self.admit = asyncio.Event()  # cleared = new arrivals are held
        self.turn_admit = asyncio.Event()  # cleared = new arrivals are held for a GPU turn (upgrade.Gate)
        self.turn_admit.set()
        self.resumed = asyncio.Event()  # set when interrupted requests may continue
        self.wave: set[str] = set()  # moved requests that continue first after a switch (switch policy)
        self.wave_done = asyncio.Event()
        self.wave_done.set()
        self.upgrading = False
        self.release_generation = 0
        self.n_engines = 0
        self.on_first_token = None  # async callback(req) after a continuation's first token (unpin)
        self.compat: dict | None = None  # preflight verdict {"weights": [...], "kv": [...]}; None = unknown
        self.manual_switch = False  # shadow modes: after preparing, wait for POST /switch (light-load runs)
        self.switch = asyncio.Event()
        # (t, seconds per token of a chunk), the last 2 minutes; a deque trimmed from the left: rebuilding a list on
        # every chunk cost O(chunks in 2 min) per chunk and, above ~500 chunks/s, saturated the event loop (every
        # stream stalled 2-25 s: DSv4 OpenR1 80/100%, MoE OpenR1 50%)
        self.token_gaps: deque[tuple[float, float]] = deque()
        self.gate = None  # upgrade.Gate while a new release starts with GPU turns
        self.serving_memory = deque()
        self.serving_growth_bytes = None
        self.memory_sampler = None
        self.stream_checks = set()
        self.stream_recovery = None
        self.retiring_old = None
        self.retirement_lock = asyncio.Lock()
        self.serving_engine = None

    def start_memory_sampling(self, engine=None):
        """Sample while old serves/prepares; never run blocking NVML or I/O in hold. The NVML reads run in a thread:
        on the event loop they stalled every stream while the new release created its CUDA contexts (DSv4 TP=4,
        0.3-0.7 s per call; 5-6% of requests over the gap bound)."""
        self.serving_engine = engine or self.engine
        async def sample():
            try:
                while True:
                    if not self.upgrading:
                        sample = await asyncio.to_thread(self._read_serving_memory)
                        if not self.upgrading:  # a hold that began during the read drops it
                            self._store_serving_memory(*sample)
                    await asyncio.sleep(0.1)
            except Exception as e:
                self.serving_memory.clear()
                self.phase("serving_memory_unavailable", reason=str(e))
        self.memory_sampler = asyncio.create_task(sample())

    def _sample_serving_memory(self):
        """Blocking NVML and log I/O, permitted only outside hold."""
        assert not self.upgrading, "serving memory sampling during hold"
        self._store_serving_memory(*self._read_serving_memory())

    def _read_serving_memory(self) -> tuple[float, list[int], list[int]]:
        """Blocking NVML only (thread-safe: touches no router state but the engine handle)."""
        import pynvml as nv
        nv.nvmlInit()
        engine = self.serving_engine or self.engine
        pgid = engine.proc.pid
        used, totals = [], []
        for gpu in gpus(self.config):
            handle = nv.nvmlDeviceGetHandleByUUID(gpu)
            totals.append(nv.nvmlDeviceGetMemoryInfo(handle, nv.nvmlMemory_v2).used)
            values = []
            for process in nv.nvmlDeviceGetComputeRunningProcesses(handle):
                try:
                    if os.getpgid(process.pid) != pgid:
                        continue
                except ProcessLookupError:
                    continue
                value = process.usedGpuMemory
                if value is None or not 0 <= value < 1 << 63:
                    raise ValueError("NVML old-engine process memory unavailable")
                values.append(value)
            if not values:
                raise ValueError(f"no NVML processes for old engine on {gpu}")
            used.append(sum(values))
        return time.time(), used, totals

    def _store_serving_memory(self, now: float, used: list[int], totals: list[int]) -> None:
        self.serving_memory.append((now, used))
        while self.serving_memory[0][0] < now - 60:
            self.serving_memory.popleft()
        with open(self.log_dir / "serving_nvml.jsonl", "a") as f:
            f.write(json.dumps({"t": now, "per_gpu_mib": [v / (1 << 20) for v in totals],
                                "old_process_bytes": used}) + "\n")

    def capture_serving_growth(self, refresh=False):
        """Bound additional serving demand by old's measured process-memory peak."""
        self.serving_growth_bytes = None
        try:
            if refresh:
                self._sample_serving_memory()
            now = time.time()
            samples = [(t, used) for t, used in list(self.serving_memory) if now - 60 <= t <= now]
            if not samples:
                raise ValueError("no NVML samples in old's last minute of serving")
            current = max(samples, key=lambda sample: sample[0])[1]
            peak = [max(used[rank] for _, used in samples) for rank in range(len(gpus(self.config)))]
            growth = peak
            self.serving_growth_bytes = growth
            self.phase("serving_memory_bound", window_s=60, samples=len(samples), growth_bytes=growth,
                       refreshed=refresh, old_peak_bytes=peak, old_current_bytes=current)
        except Exception as e:
            self.phase("serving_memory_unavailable", reason=str(e))

    def waiting(self, older_than: float = 1.0) -> int:
        """Requests that have waited more than `older_than` s for their first token: the serving release is
        behind (upgrade.Gate's grant rule)."""
        now = time.time()
        return sum(1 for q in self.reqs.values() if not q.out and now - q.t_arrive > older_than)

    def stalled(self, longer_than: float = 1.0) -> int:
        """Requests decoding (first token received, not finished) that have gone more than `longer_than` s without a
        token: the serving release is slowed even when nothing new arrives (upgrade.Gate, adaptive mode)."""
        now = time.time()
        return sum(1 for q in self.reqs.values()
                   if q.out and not q.done and len(q.out) < q.max_tokens and now - q.t_last > longer_than)

    def unstarted(self) -> int:
        """Requests without their first token yet: their prefill is in the serving release's next steps."""
        return sum(1 for q in self.reqs.values() if not q.out)

    def tpot(self, start: float, end: float) -> float | None:
        """Mean time per token that clients saw in [start, end) (logged with each GPU turn, upgrade.Gate). The
        mean, as in a client's TPOT: a pause adds one long gap among many short ones, which a median would not show."""
        xs = []
        for t, g in reversed(self.token_gaps):  # newest first: [start, end) is recent, stop at its start
            if t < start:
                break
            if t < end:
                xs.append(g)
        return sum(xs) / len(xs) if xs else None

    def phase(self, name: str, **extra) -> dict:
        rec = {"phase": name, "t": time.time(), **extra}
        with open(self.log_dir / "router_phases.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def pool_size(self) -> dict:
        """An engine that takes over the old one's KV needs its exact block count. Without a fixed pool in the
        config (vLLM sized it from free memory) it is the old engine's, from the keeper's KV descriptor."""
        if "num_gpu_blocks_override" in self.config["engine_args"]:
            return {}
        from veer.upgrade import _keeper_one

        return {"num_gpu_blocks_override": _keeper_one(gpus(self.config)[0], "get", key="kv_descriptor")["value"]["num_blocks"]}

    def start_engine(self, version: str, role: str = "vanilla", **overrides) -> Engine:
        """Launch a driver; `role` picks per-role engine args and env from the config (see bench/run.py)."""
        c = self.config
        if self.n_engines == 1:
            self.capture_serving_growth()
        pool = self.pool_size() if role in ("attach", "attach-weights", "attach-translate") else {}
        spec = c.get("roles", {}).get(role, c.get("roles", {}).get("attach", {}) if role == "attach-translate" else {})
        args = target_args(c, role, pool, new_engine=bool(self.n_engines and version == c.get("new")), **overrides)
        env = {**visible(c, version), **c.get("env", {}), **spec.get("env", {})}
        if self.n_engines and version == c.get("new"):
            env.update(c.get("new_env", {}))
        env["VEER_PAUSE_TIMEOUT_S"] = str(c.get("pause_timeout_s", 60))
        if role == "attach-translate":
            env["VEER_ROLE"] = role
        if role in ("attach", "attach-translate") and "port" in c:  # its start-up asks for GPU turns (upgrade.Gate; granted at once
            env["VEER_GATE"] = f"http://127.0.0.1:{c['port']}"  # without a gate); no port: no router to ask
        port = c["driver_ports"][self.n_engines % 2]
        self.n_engines += 1
        self.phase("engine_launch", version=version, role=role, port=port)
        self.newest = Engine(version, port, args, env, self.log_dir / f"driver_{self.n_engines}_{version}_{role}.log",
                             step_log=c.get("step_log", False))
        return self.newest

    async def preflight(self) -> None:
        """Ask the new release (veer.vllm_adapter.preflight, in its env) whether it can reuse the old
        engine's weights and KV, before any upgrade. A failed preflight leaves `compat` unknown and is
        logged; the attach engine's own checks still decide then."""
        c = self.config
        args = target_args(c, "attach", self.pool_size())
        python = ROOT / yaml.safe_load((ROOT / "configs/envs.yaml").read_text())[c["new"]] / "bin/python"
        t0 = time.time()
        proc = await asyncio.create_subprocess_exec(
            python, "-m", "veer.vllm_adapter.preflight", "--engine-args", json.dumps(args), cwd=ROOT,
            env={**os.environ, **visible(c, c["new"]), **c.get("env", {}), **c.get("roles", {}).get("attach", {}).get("env", {}), **c.get("new_env", {})},
            stdout=asyncio.subprocess.PIPE, stderr=open(self.log_dir / "preflight.log", "w"))
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=600)
        except asyncio.TimeoutError:  # a hung preflight must not take the router down: verdict unknown
            proc.kill()
            await proc.wait()
            self.phase("preflight", seconds=time.time() - t0, error="timeout after 600 s; see preflight.log")
            return
        lines = out.decode().strip().splitlines()
        if proc.returncode == 0 and lines:
            self.compat = json.loads(lines[-1])
            self.phase("preflight", seconds=time.time() - t0, **self.compat)
        else:
            self.phase("preflight", seconds=time.time() - t0, error=f"exit {proc.returncode}; see preflight.log")

    # --- primitives used by upgrade modes -------------------------------------------------------
    def hold(self) -> None:
        self.release_generation += 1
        self.admit.clear()
        self.resumed.clear()
        self.upgrading = True

    def interrupt(self) -> None:
        """Cut every in-flight stream by cancelling its task (reliable, unlike waiting for a dead
        socket's EOF); the handlers wait for `release()` and then continue."""
        for r in self.reqs.values():
            if r.task is not None:
                r.interrupted = True  # also a stream that already failed, e.g. because its engine died
                if not r.task.done():
                    r.task.cancel()

    async def drain_outputs(self):
        deliveries = [getattr(q,"delivery",None) for q in self.reqs.values()]
        await asyncio.gather(*(t for t in deliveries if t is not None), return_exceptions=True)

    def release(self, first: list[str] = (), hold_s: float = 1.0) -> None:
        """Let interrupted requests continue and admit new arrivals. With `first`, those requests continue
        first; the other interrupted requests and new arrivals wait until each of them has its first token,
        or `hold_s` at most."""
        self.upgrading = False
        self.release_generation += 1
        generation = self.release_generation
        if first:
            self.wave = set(first)
            self.wave_done.clear()
            loop = asyncio.get_running_loop()
            loop.call_later(hold_s, lambda: self.wave_done.set() if generation == self.release_generation else None)
            loop.create_task(self._admit_after_wave(time.time(), generation))
        else:
            self.wave.clear()
            self.wave_done.set()
            self.admit.set()
        self.resumed.set()

    async def _admit_after_wave(self, t0: float, generation: int) -> None:
        await self.wave_done.wait()
        if generation != self.release_generation:
            return
        self.phase("admitted", waited_s=time.time() - t0, still_waiting=len(self.wave))
        self.wave = set()
        self.admit.set()

    async def wait_idle(self) -> None:
        while self.reqs:
            await asyncio.sleep(0.05)

    # --- client API ------------------------------------------------------------------------------
    async def generate(self, request: web.Request) -> web.StreamResponse:
        b = await request.json()
        await self.admit.wait()
        resp = web.StreamResponse()
        await resp.prepare(request)
        await self.turn_admit.wait()  # no await between this and entering self.reqs (Gate counts unstarted ones)
        r = Req(b["request_id"], b["prompt_token_ids"], b["max_tokens"], b.get("temperature", 0.0),
                b.get("seed"), b.get("ignore_eos", False), resp, top_p=b.get("top_p", 1.0), top_k=b.get("top_k", 0))
        assert r.id not in self.reqs, f"duplicate request id {r.id}"
        self.reqs[r.id] = r
        try:
            while not r.done and len(r.out) < r.max_tokens:
                if r.attempt and not self.resumed.is_set():
                    await self.resumed.wait()
                if r.attempt and not self.wave_done.is_set() and r.id not in self.wave:
                    await self.wave_done.wait()
                    if not self.resumed.is_set():
                        continue
                if r.done or len(r.out) >= r.max_tokens:
                    break
                engine = self.engine
                r.task = asyncio.create_task(self._stream(engine, r))
                try:
                    await r.task
                except asyncio.CancelledError:
                    if not r.interrupted:  # the client went away, not an upgrade
                        raise
                except (*STREAM_ERRORS, StreamControlError) as e:
                    check = asyncio.create_task(self._stream_failed(engine, e))
                    self.stream_checks.add(check)
                    try:
                        handled = await check
                    finally:
                        self.stream_checks.discard(check)
                    if not (handled or self.upgrading or r.interrupted):
                        raise
                    await self.resumed.wait()
                r.interrupted = False
                r.attempt += not r.done
            await resp.write(b'{"done": true}\n')
        finally:
            del self.reqs[r.id]
        return resp

    async def _stream_failed(self, engine, error):
        """Classify before deletion; only an unhealthy engine warrants global replay."""
        if self.upgrading or engine is not self.engine:
            return True
        if getattr(self, "xlate_cleanup", None) is None and not isinstance(error, StreamControlError):
            return False
        if getattr(self, "xlate_cleanup", None) is None and self.retiring_old is None:
            return False
        cause, dead = error, False
        while cause is not None:
            dead |= type(cause).__name__ == "EngineDeadError" or "EngineDeadError" in str(cause)
            cause = cause.__cause__
        unhealthy = dead or not await Engine.healthy(engine)
        if self.upgrading or engine is not self.engine:
            return True
        if getattr(self, "xlate_cleanup", None) is None and self.retiring_old is None:
            return False
        self.phase("stream_failed", reason=str(error), unhealthy=unhealthy,
                   control=isinstance(error, StreamControlError))
        if unhealthy:
            if getattr(self, "xlate_cleanup", None) is not None:
                self.xlate_stream_error = error
                self.hold()
                self.interrupt()
            else:
                from veer.upgrade import _recover_released
                if self.stream_recovery is None or self.stream_recovery.done():
                    self.hold()
                    self.interrupt()
                    self.stream_recovery = asyncio.create_task(
                        _recover_released(self, self.retiring_old or engine, engine, error))
                await asyncio.shield(self.stream_recovery)
            return True
        return isinstance(error, StreamControlError)

    async def _stream(self, engine: Engine, r: Req) -> None:
        body, t_issue, first = r.body(), time.time(), True
        async with engine.session.post(engine.url + "/generate", json=body) as s:
            async for line in s.content:
                msg = json.loads(line)
                if first and r.attempt:
                    self._log_continuation(r, engine, body, msg.get("cached"), t_issue)
                r.done = bool(msg["done"])
                await r.emit(msg["t"])
                now = time.time()
                if r.t_last and msg["t"]:
                    self.token_gaps.append((now, (now - r.t_last) / len(msg["t"])))
                    while self.token_gaps[0][0] < now - 120:
                        self.token_gaps.popleft()
                r.t_last = now
                if first and r.id in self.wave:
                    self.wave.discard(r.id)
                    if not self.wave:
                        self.wave_done.set()
                try:
                    if first and r.attempt and self.on_first_token:
                        await self.on_first_token(r)
                    if r.done:
                        await engine.call("utility", "veer_ack_outputs", [body["request_id"]])
                except Exception as e:
                    raise StreamControlError(f"{type(e).__name__}: {e}") from e
                first = False
        if not r.done and not self.upgrading:
            raise ConnectionError(f"engine {engine.version} ended request {r.id} early")

    def _log_continuation(self, r: Req, engine: Engine, body: dict, cached: int | None, t_issue: float) -> None:
        rec = {"id": r.id, "attempt": r.attempt, "version": engine.version, "t_issue": t_issue,
               "t_first": time.time(), "prompt_len": len(body["prompt_token_ids"]), "cached": cached}
        with open(self.log_dir / "continuations.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    async def upgrade(self, request: web.Request) -> web.Response:
        from veer import upgrade

        b = await request.json()
        mode, self.manual_switch = b["mode"], b.get("manual_switch", False)
        self.switch.clear()
        t0 = self.phase("trigger", mode=mode)["t"]
        await getattr(upgrade, mode.replace("-", "_"))(self)
        self.phase("upgrade_done", mode=mode)
        return web.json_response({"mode": mode, "seconds": time.time() - t0})

    async def await_switch(self) -> None:
        """With `manual_switch`, a prepared new engine waits here until POST /switch; the switch is then
        separate from the release event (retirement time excludes preparation)."""
        if self.manual_switch:
            self.phase("prepared")
            await self.switch.wait()

    async def gate_call(self, request: web.Request) -> web.Response:
        """A rank of a starting release asks for a GPU turn (want, answered when granted) or ends it (done)."""
        if self.gate is not None:
            body, op = await request.json(), request.match_info["op"]
            assert op in ("want", "resume", "yield", "done"), f"unknown gate operation: {op}"
            await (self.gate.want(body["what"], body["rank"], resume=op == "resume")
                   if op in ("want", "resume") else self.gate.done(body["rank"], compiling=op == "yield"))
        return web.json_response({})

    async def do_switch(self, _: web.Request) -> web.Response:
        self.switch.set()
        return web.json_response({})

    async def state(self, _: web.Request) -> web.Response:
        """Debugging aid: every request the router holds."""
        version = self.engine.version if self.engine and self.engine.proc.poll() is None else None
        return web.json_response({"serving_version": version, "upgrading": self.upgrading, "admit": self.admit.is_set(), "reqs": [
            {"id": r.id, "attempt": r.attempt, "prompt": len(r.prompt), "out": len(r.out), "max": r.max_tokens, "done": r.done,
             "streaming": r.task is not None and not r.task.done()} for r in self.reqs.values()]})

    async def reset_prefix_cache(self, _: web.Request) -> web.Response:
        """Calibration only (bench.run knee_curve): forget cached prefixes between load steps that reuse records."""
        await asyncio.wait_for(self.wait_idle(), 60)
        deadline = time.time() + 60  # the engine refuses while it still aborts the cut requests
        while not await self.engine.call("utility", "reset_prefix_cache"):
            assert time.time() < deadline, "reset_prefix_cache refused for 60 s"
            await asyncio.sleep(0.5)
        return web.json_response({})

    async def shutdown(self, _: web.Request) -> web.Response:
        if self.memory_sampler is not None:
            self.memory_sampler.cancel()
            await asyncio.gather(self.memory_sampler, return_exceptions=True)
        if self.engine:
            await self.engine.kill()
        asyncio.get_running_loop().call_later(0.1, os._exit, 0)
        return web.json_response({})


async def serve(config: dict) -> None:
    from veer import upgrade

    router = Router(config)
    router.engine = await upgrade.start_first(router)
    if config.get("first_role", "vanilla") != "vanilla":  # keeper modes: decide reuse before the trigger
        await router.preflight()
    router.release()
    app = web.Application(client_max_size=1 << 30)
    app.add_routes([web.post("/generate", router.generate), web.post("/upgrade", router.upgrade),
                    web.post("/shutdown", router.shutdown), web.get("/state", router.state), web.post("/switch", router.do_switch),
                    web.post("/reset_prefix_cache", router.reset_prefix_cache),
                    web.post("/gate/{op}", router.gate_call), web.get("/health", lambda _: web.json_response({}))])
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", config["port"]).start()
    router.phase("router_ready")
    await asyncio.Event().wait()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    asyncio.run(serve(json.loads(Path(p.parse_args().config).read_text())))


if __name__ == "__main__":
    main()
