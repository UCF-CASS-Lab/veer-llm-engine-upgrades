"""Upgrade modes: one function per mode, each logging a timestamp per phase.

Every mode takes the running `Router`; the router's config names the old and new release (`old`, `new`).
"""

import contextlib
import asyncio
import json
import os
import signal
import socket
import time
from pathlib import Path

from veer.keeper import recv_msg, send_msg, socket_path
from veer.router import Router, gpus, target_args


async def start_first(r: Router):
    """The engine serving before the upgrade (vanilla vLLM for the baselines)."""
    engine = r.start_engine(r.config["old"], r.config.get("first_role", "vanilla"))
    await engine.wait_ready()
    r.phase("old_ready")
    r.start_memory_sampling(engine)
    return engine


async def _start_new(r: Router, role: str = "vanilla", **overrides):
    new = r.start_engine(r.config["new"], role, **overrides)
    try:
        await new.wait_ready()
    except Exception:
        await new.kill()  # never leave a half-started engine holding GPU memory
        raise
    r.phase("new_ready")
    return new


async def drain(r: Router) -> None:
    """Hold arrivals, wait for every in-flight request to finish, kill old, start new, release."""
    r.hold()
    r.phase("hold")
    await r.wait_idle()
    r.phase("drained")
    await r.engine.kill()
    r.phase("old_killed")
    r.engine = await _start_new(r)
    r.release()
    r.phase("released")


async def restart(r: Router) -> None:
    """Hold, cut in-flight streams, kill old, start new, re-issue continuations (full recompute)."""
    r.hold()
    r.phase("hold")
    r.interrupt()
    await r.engine.kill()
    r.phase("old_killed")
    r.engine = await _start_new(r)
    r.release()
    r.phase("released")


async def steady(r: Router) -> None:
    """No upgrade: the trigger only marks the time (steady-state overhead runs)."""


steady_keeper = steady


async def _freeze(r: Router) -> list[dict]:
    """Start of the pause, the adoption point: hold arrivals, stop the old engine's scheduler at a step
    boundary, wait until every rank's device work is done (no late write), export unfinished requests."""
    r.pause_started = time.monotonic()
    r.hold()
    r.phase("hold")
    while (records := await _call(r, r.engine, "utility", "veer_freeze")) is None:  # a batch still in flight
        await asyncio.sleep(0.001)  # veer_freeze also synchronized every rank's device
    r.phase("frozen", requests=len(records), blocks=sum(len(x["blocks"]) for x in records),
            seconds=time.monotonic() - r.pause_started, in_pause=True)
    return records


async def _checksums(engine, records: list[dict]) -> list:
    """Per-block KV checksums of every block the exported requests hold, one list per rank."""
    blocks = sorted({b for x in records for g in (x["blocks"], *x["more"]) for b in g})
    return await engine.call("rpc", "veer_kv_checksum", blocks) if blocks else []


async def _warm(r: Router, new) -> None:
    """Exercise what vLLM's own warm-up misses, on the new engine's scratch KV, so nothing JIT-compiles at the
    switch: its top-k/top-p and Gumbel sampling kernels (vLLM warms up greedy only; compiling them at the first
    sampled request after the switch would stall every moved stream) and a prefill over a cached prefix.
    Then reset its prefix cache: the warm-up's blocks hold scratch garbage and must never be matched."""
    bs = target_args(r.config, "attach")["block_size"]
    prompt = [1000 + i for i in range(4 * bs)]
    for body in ({"request_id": "veer-warm-0", "prompt_token_ids": prompt, "max_tokens": 4, "temperature": 0.6,
                  "top_p": 0.95, "top_k": 20, "seed": 0},
                 {"request_id": "veer-warm-1", "prompt_token_ids": prompt + [2000 + i for i in range(bs)],
                  "max_tokens": 4, "temperature": 0.0}):
        # in a GPU turn when the old release serves beside it: unregulated, the two releases slowed each other's
        # steps (32B TP=4: ~0.9 s; GH200: the old release's steps 340-760 ms instead of ~175 ms); the sampling kernels load from Triton's disk cache
        async with r.gate.router_turn("router_warmup") if getattr(r, "gate", None) else contextlib.nullcontext():
            async with new.session.post(new.url + "/generate", json=body) as resp:
                assert resp.status == 200, f"warm-up on {new.version}: HTTP {resp.status} {await resp.text()}"
                await resp.read()
    assert await new.call("utility", "reset_prefix_cache"), f"{new.version}: reset_prefix_cache refused"
    r.phase("warmed")


async def _prepare(r: Router, new) -> None:
    """Outside the pause: warm the ready attach engine's remaining kernels on its scratch KV (`_warm`), pin
    every block of its pool (it can allocate none), then map the live KV under the same addresses. The pause
    is then metadata only."""
    await _warm(r, new)
    await new.call("utility", "veer_pin_all")
    if getattr(r, "translating", False):
        await _prepare_translation(r, new)
    else:
        await new.call("rpc", "veer_activate")
    r.phase("prepared_translate" if getattr(r, "translating", False) else "activated")


class Gate:
    """GPU turns on demand while the new release starts beside the old one (`shadow`; config `prepare_gate:
    {r_tpot, lease_s}` overrides the defaults). Time-shared, both releases crawl (a tensor-parallel step needs
    every GPU at once, and each GPU switches contexts on its own: at 32B TP=4 the old release fell to a tenth of
    its throughput during CUDA-graph capture). So the new release's start-up asks for the GPUs around each piece
    of GPU work (the profile run, a warm-up, one CUDA graph's warm-up and capture; worker.turn),
    every tensor-parallel rank at the same point. When all ranks asked, the old release stops at a step
    boundary (veer_yield), they run alone at full speed, synchronize, and the old release resumes. Outside
    turns the new release is never stopped, so its CPU work (compilation, Python) overlaps serving.
    Grant rule: a turn of w seconds adds w to one gap of every stream; the old release serves at least w / r
    seconds between turns, so time per token grows by at most a factor 1 + r, and longer while a request has
    waited over a second for its first token (at most 3 w / r). Prefill: a step with a prefill can take as long as a
    turn (DSv4: ~0.2 s at any prompt length, against ~14 ms decode-only), and a turn next to one adds both to every
    stream's gap. So a turn starts once the requests without a first token have it (at most 0.5 s), new arrivals wait
    at the router during the turn, and they enter after the old release's first token after the turn (at most
    0.1 s): that step is decode-only, and their prefill comes after it. Lease: a turn not done within max(lease_s,
    3 w) kills the new release (the start fails, `shadow` falls back to `cold`). SIGSTOP of the old release
    is the backstop if it does not reach a step boundary within 0.5 s.
    Adaptive (`mode: adaptive`): co-running is cheaper where the GPUs have room for both releases (4x GH200, NVLink:
    upgrades ~40 s shorter, no request waits over 1.5 s for its first token), turns where they do not (4x
    RTX PRO 4000 over PCIe, 32B TP=4: a tenth of the throughput). So turns are granted at once, without stopping the
    old release, until the mean time per token clients see over the last 2 s exceeds `slow_x` times its mean over the
    30 s before the trigger (Router.tpot; relative, so one rule for every platform and workload: Qwen3-30B-A3B TP=4
    on RTX reaches 12-52x during CUDA-graph capture, where NCCL all-reduce of the two releases time-shares the
    GPUs, DSv4 on GH200 at most 7.2x, no-upgrade runs at most 4.1x; replayed on every cell), a request
    has waited over `wait_s` for its first token (Router.waiting), or a decoding request has gone over `stall_s`
    without a token (Router.stalled); the last two are absolute backstops (an RTX stall, 0.65-1.1 s, is 16x the
    OpenR1 TPOT bound but mostly under 1 s: alone they engaged at 3 of 9 cells, late). From the next turn on, turns
    are paced as above (`gate_engaged`, logged). Which mode a turn takes is fixed when the first rank asks for it,
    so every rank of a turn takes the same."""

    def __init__(self, r: Router, old, n: int, r_tpot: float = 0.5, lease_s: float = 60.0, mode: str = "paced",
                 wait_s: float = 1.5, stall_s: float = 1.0, slow_x: float = 8.0):
        assert mode in ("paced", "adaptive"), f"prepare_gate mode {mode!r}: paced or adaptive"
        self.router, self.old, self.n, self.rate, self.lease_s = r, old, n, r_tpot, lease_s
        self.wait_s, self.stall_s, self.slow_x = wait_s, stall_s, slow_x
        self.engaged = mode == "paced"  # turns are paced from now on
        self.turn_gated: dict[int, bool] = {}  # turn index -> paced, fixed by the first rank that asks for it
        self.asked: dict[int, int] = {}  # rank -> turns it asked for
        self.free: set[int] = set()  # ranks inside a turn granted without stopping the old release
        self.pending, self.ready = {}, {}
        self.members, self.holders = set(), set()
        self.state = asyncio.Lock()
        self.busy = asyncio.Lock()  # one turn at a time; released by _resume
        self.w, self.last_end, self.stopped, self.lease = 0.0, 0.0, False, None
        self.expired = False
        self.watch = None if self.engaged else asyncio.get_running_loop().create_task(self._watch())

    async def want(self, what: str, rank: int, *, resume: bool = False) -> None:
        """Join an outer turn, or return from compilation within the current turn."""
        if resume and rank in self.free:
            return
        if not resume:
            k = self.asked.get(rank, 0)
            self.asked[rank] = k + 1
            if not self.turn_gated.setdefault(k, self.engaged):  # adaptive, not engaged: co-run
                self.free.add(rank)
                return
        async with self.state:
            if self.expired:
                return
            if resume:
                assert rank in self.members and rank not in self.holders
                if self.holders:
                    self.holders.add(rank)
                    return
                fut = self.ready.setdefault(rank, asyncio.get_running_loop().create_future())
            else:
                assert rank not in self.members
                fut = self.pending.setdefault(rank, asyncio.get_running_loop().create_future())
            await self._advance(what)
        await asyncio.shield(fut)

    @contextlib.asynccontextmanager
    async def router_turn(self, what: str):
        """A turn the router takes itself (the new release's warm-up requests), paced, leased and logged as the
        workers' turns are; it waits for a rank turn in progress (`busy`). Adaptive, not engaged: no turn."""
        if not self.engaged:
            yield
            return
        await self.busy.acquire()
        await self._grant(what)
        try:
            yield
        finally:
            await self._resume()

    async def done(self, rank: int, *, compiling: bool = False) -> None:
        """Give back this rank's GPU claim; only an outer exit removes its membership."""
        if rank in self.free:
            if not compiling:
                self.free.discard(rank)
            return
        async with self.state:
            if self.expired:
                return
            assert rank in self.members
            self.holders.discard(rank)
            if not compiling:
                self.members.remove(rank)
            if not self.holders:
                await self._resume()
            await self._advance(self.what)

    async def _watch(self) -> None:
        """Adaptive mode: engage pacing once clients' time per token over 2 s is over `slow_x` times its mean before
        the trigger, a request has waited over `wait_s` for its first token, or a decoding request over `stall_s` for
        its next one."""
        t0 = time.time()
        base = self.router.tpot(t0 - 30, t0)  # None without decoding traffic: then only the backstops apply
        self.router.phase("gate_adaptive", wait_s=self.wait_s, stall_s=self.stall_s, slow_x=self.slow_x,
                          base_tpot_s=base)
        while not self.engaged and not self.expired:
            await asyncio.sleep(0.5)
            now = time.time()
            tpot = self.router.tpot(now - 2, now)
            slow = base is not None and tpot is not None and tpot > self.slow_x * base
            waiting, stalled = self.router.waiting(self.wait_s), self.router.stalled(self.stall_s)
            if slow or waiting or stalled:
                self.engaged = True
                reason = ("time per token over slow_x times its value before the trigger" if slow else
                          "a request waited for its first token" if waiting else
                          "a decoding request waited for its next token")
                self.router.phase("gate_engaged", reason=reason, tpot_s=tpot, base_tpot_s=base, waiting=waiting,
                                  stalled=stalled, wait_s=self.wait_s, stall_s=self.stall_s, slow_x=self.slow_x,
                                  after_s=round(now - t0, 1))

    def close(self) -> None:
        if self.watch is not None:
            self.watch.cancel()

    async def _advance(self, what: str) -> None:
        if not self.members and len(self.pending) == self.n:
            self.members = set(self.pending)
            self.ready, self.pending = self.pending, {}
        if self.members and self.ready.keys() == self.members:
            await self.busy.acquire()
            await self._grant(what)
            self.holders = set(self.members)
            ready, self.ready = self.ready, {}
            for fut in ready.values():
                fut.set_result(None)

    async def _grant(self, what: str) -> None:
        t_want, gap = time.time(), self.w / self.rate
        while (since := time.time() - self.last_end) < gap or (self.router.waiting() and since < 3 * gap):
            await asyncio.sleep(0.005)
        t_hold = time.time()
        while self.router.unstarted() and time.time() - t_hold < 0.5:
            await asyncio.sleep(0.002)
        self.router.turn_admit.clear()  # no await since the check: no arrival entered in between
        t_yield = time.time()
        while not await self.old.call("utility", "veer_yield"):
            if time.time() - t_yield > 0.5:  # backstop: no step boundary in time
                os.killpg(self.old.proc.pid, signal.SIGSTOP)
                self.stopped = True
                break
            await asyncio.sleep(0.001)
        newest = getattr(self.router, "newest", None)
        self.t_grant, self.what, self.target = time.time(), what, newest and newest.proc.pid
        self.turn = {"what": what, "wait_s": round(t_hold - t_want, 3), "prefill_wait_s": round(t_yield - t_hold, 3),
                     "unstarted": self.router.unstarted(), "yield_s": round(self.t_grant - t_yield, 4),
                     "stopped": self.stopped, "gap_s": round(gap, 3)}
        self.lease = asyncio.get_running_loop().call_later(max(self.lease_s, 3 * self.w), self._expire)

    def _expire(self) -> None:
        self.router.phase("fallback", to="cold", reason=f"turn {self.what!r} not done within its lease")
        self.expired = True
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.target or self.router.newest.proc.pid, signal.SIGKILL)
        for fut in [*self.pending.values(), *self.ready.values()]:
            if not fut.done():
                fut.set_result(None)
        asyncio.get_running_loop().create_task(self._resume())

    async def _resume(self) -> None:
        if self.lease is None:  # already resumed (lease expired)
            return
        self.lease.cancel()
        self.lease, now = None, time.time()
        self.w, self.last_end = now - self.t_grant, now
        if self.stopped:
            os.killpg(self.old.proc.pid, signal.SIGCONT)
            self.stopped = False
        await self.old.call("utility", "veer_unfreeze")
        asyncio.get_running_loop().create_task(self._admit_after_step(time.time()))
        tpot = self.router.tpot(now - 5, now)
        self.router.phase("turn", **self.turn, w_s=round(self.w, 3), tpot_ms=tpot and round(tpot * 1000, 1))
        self.busy.release()

    async def _admit_after_step(self, t0: float) -> None:
        """Admit the arrivals held during the turn once a token came after it (a decode-only step), at most 0.1 s."""
        gaps = self.router.token_gaps
        while time.time() - t0 < 0.1 and not (gaps and gaps[-1][0] > t0):
            await asyncio.sleep(0.002)
            gaps = self.router.token_gaps
        self.router.turn_admit.set()


async def _pause(r: Router, old, new, inject: bool) -> bool:
    """The pause of a prepared upgrade: freeze old, adopt into new, release. Before a translation release
    or publication RPC is dispatched, failure can roll back to the old engine's intact KV. After dispatch,
    queued keeper handlers may still change ownership/metadata, so failure kills both engines and replays.
    Returns False after a rollback (logged with its reason). If the old release
    has died, there is nothing to roll back to: after the freeze the adoption needs only the exported records,
    and before it the prepared new release takes over and replays every request from what its client has.
    `fail_in_pause` (config, tests only) injects "inject" (an exception before the release),
    "kill_old_after_freeze" or "kill_old_before_freeze"."""
    fail = r.config.get("fail_in_pause")
    r.xlate_dropped = False
    r.xlate_release_dispatched = False
    r.xlate_publish_dispatched = False
    r.xlate_cleanup = None
    r.xlate_stream_error = None
    r.old_rpc_failed = False
    freeze_started = freeze_done = False
    try:
        if getattr(r, "translating", False):
            r.xlate_sources = [_keeper_one(g, "get", key="pool/kv_cache")["value"] for g in gpus(r.config)]
            for gpu, records in zip(gpus(r.config), r.xlate_sources):
                _keeper_one(gpu, "put", key="pool/kv_cache_old", value=records)
            _keeper(r, "put", key="xlate_source_released", value=False)
        if fail == "kill_old_before_freeze":  # the old release dies in the pause, before its records are out
            r.hold()
            await old.kill()
        freeze_started = True
        records = await asyncio.wait_for(_freeze(r), _timeout(r))
        freeze_done = True
        if fail == "kill_old_after_freeze":
            await old.kill()
        before = await _checksums(old, records) if r.config.get("verify_kv") and not getattr(r, "translating", False) else None
        r.interrupt()
        t = time.monotonic()
        await asyncio.wait_for(r.drain_outputs(), _timeout(r))
        r.phase("pause_drain", seconds=time.monotonic() - t, in_pause=True)
        await asyncio.wait_for(_adopt(r, new, records, inject, before), _timeout(r))
        return True
    except Exception as e:
        if r.engine is new:
            await _recover_released(r, old, new, e)
            return True
        translating = getattr(r, "translating", False)
        await new.kill()
        try:
            released = translating and (r.xlate_release_dispatched or r.xlate_publish_dispatched or
                any(x["value"] for x in _keeper(r, "get", key="xlate_source_released")))
        except Exception:
            released = True
        reason = f"{type(e).__name__}: {e}"
        if r.old_rpc_failed or (freeze_started and not freeze_done):
            await old.kill()
        if not released and old.proc.poll() is None:
            try:
                if translating and r.xlate_dropped:
                    await _rpc(r, old, "veer_restore_kv")
                await _call(r, old, "utility", "veer_unfreeze")
            except Exception as restore_error:
                released = True
                reason += f"; restore failed: {restore_error}"
            else:
                r.phase("rollback", reason=reason)
                if translating:
                    _discard_translation(r)
                r.on_first_token = None
                r.release()
                r.phase("released", rolled_back=True)
                return False
        r.phase("fallback", to="replay", reason=f"release/publication dispatched, source unavailable, or old died ({reason})")
        r.interrupt()
        await old.kill()
        if translating:
            new = await _replay_translation(r, new)
        else:
            new = await _start_new(r, "attach-weights")
        r.engine, r.on_first_token = new, None
        r.release()
        r.phase("released", replayed=True)
        return True


async def _adopt(r: Router, new, records: list[dict], inject: bool, before: list | None) -> None:
    """The rest of the pause, after `_freeze`: (given `before`) check that every exported block is bitwise
    unchanged on every rank, forward tokens the clients have not seen (exactly-once delivery), inject the
    preserved blocks, return the blocks the new engine pinned in `_prepare`, and release. Interrupted
    requests continue on the new engine; each one's blocks are unpinned after its first token."""
    if inject and not r.config["engine_args"].get("enable_prefix_caching", True):
        r.phase("fallback", to="recompute", reason="prefix caching off: moved KV is installed through the prefix cache")
        inject = False
    if getattr(r, "translating", False):
        t = time.monotonic()
        translated = await _translate(r, new, records if inject else [])
        r.phase("pause_copy", seconds=time.monotonic() - t, in_pause=True)
        if inject:
            records = translated
    inject_start = time.monotonic()
    if before is not None:
        after = await _checksums(new, records)
        bad = sum(a != b for ra, rb in zip(before, after) for a, b in zip(ra, rb))
        r.phase("kv_verified", blocks=len(before[0]) if before else 0, ranks=len(before), differing=bad)
        assert bad == 0 and len(before) == len(after), f"KV checksums differ for {bad} blocks"
    live = []
    for x in records:  # tokens generated before the freeze that never reached the client
        req = r.reqs.get(x["id"].split("#")[0])
        if req is None:  # the client went away
            continue
        full, seen = x["prompt"] + x["output"], req.prompt + req.out
        assert full[:len(seen)] == seen, f"{req.id}: router and engine disagree on the tokens so far"
        req.done = req.done or bool(x.get("done"))
        if len(full) > len(seen):
            await req.emit(full[len(seen):])
        req.done = req.done or bool(x.get("done"))
        if not req.done and len(req.out) < req.max_tokens:
            live.append(x)
    if inject:  # only requests that will continue, so every pin is released by a first token
        res = await new.call("utility", "veer_inject", live, True)  # also unpins the blocks pinned in _prepare
        r.phase("injected", **res)
        with open(r.log_dir / "inject.jsonl", "a") as f:
            f.writelines(json.dumps({"id": x["id"], "computed": x["computed"], "blocks": len(x["blocks"]),
                                     "tokens": len(x["prompt"]) + len(x["output"])}) + "\n" for x in live)
        pins = {x["id"].split("#")[0]: x["id"] for x in live}

        async def unpin(req) -> None:
            if req.id in pins:
                await new.call("utility", "veer_unpin", [pins[req.id]])
                pins.pop(req.id)

        r.on_first_token = unpin
    else:
        await new.call("utility", "veer_unpin_all")
    r.phase("pause_inject", seconds=time.monotonic() - inject_start, in_pause=True, records=len(live))
    if r.config.get("fail_in_pause") == "inject":  # test only: a failure inside the pause, before the release
        raise RuntimeError("injected failure in the pause (config fail_in_pause)")
    release_start = time.monotonic()
    if getattr(r, "translating", False):
        await _publish_translation(r, new)
    r.retiring_old = r.engine
    r.engine = new
    # Switch policy: moved requests that were decoding continue first; moved requests still in prefill and new
    # arrivals wait until each of those has its first token (at most switch_hold_s), so a long prefill admitted
    # at the switch cannot stall them.
    first = [x["id"].split("#")[0] for x in live if x["output"]] if r.config.get("switch_policy", True) else []
    r.release(first, r.config.get("switch_hold_s", 1.0))
    r.phase("released", first_wave=len(first), release_s=time.monotonic() - release_start,
            pause_s=time.monotonic() - getattr(r, "pause_started", release_start))
    if getattr(r, "translating", False) and getattr(r, "xlate_prebacked", False):
        r.xlate_cleanup = asyncio.create_task(_release_translation(r, new))


def _keeper_one(gpu: str, op: str, **args) -> dict:
    """One request to one GPU's keeper, from the tools env (the router never imports torch)."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(socket_path(gpu))
    send_msg(sock, {"op": op, **args})
    reply = recv_msg(sock)[0]
    sock.close()
    assert "ok" in reply, f"keeper {op} on {gpu}: {reply}"
    return reply


def _keeper(r: Router, op: str, **args) -> list[dict]:
    """The same request to every GPU's keeper (one per tensor-parallel rank)."""
    return [_keeper_one(gpu, op, **args) for gpu in gpus(r.config)]


KV_DIFFERS = "KV descriptor differs from the stored one"


def _reuse(r: Router) -> tuple[str, str]:
    """What the new release can reuse, from the preflight verdict: "full", "translate", "weights" or "none", and why.
    Unknown (no preflight) counts as "full": the attach engine's own checks then decide."""
    c = r.compat or {"weights": [], "kv": []}
    if c["weights"]:
        return "none", "weights: " + "; ".join(c["weights"][:3])
    if c["kv"]:
        return "weights", "; ".join(c["kv"])
    return ("translate", "; ".join(c["kv_translate"])) if c.get("kv_translate") else ("full", "")


async def _attach(r: Router, **overrides):
    """Start the new engine in the attach role; return it, or (None, reason) if it cannot start (weights
    that do not match, too little memory) or its KV layout differs from the stored one. A KV
    difference the preflight missed is recorded, so later decisions use it."""
    try:
        new = await _start_new(r, "attach-translate" if getattr(r, "translating", False) else "attach", **overrides)
    except (AssertionError, TimeoutError) as e:
        return None, f"attach engine did not start: {e}"
    try:
        compatible = await _call(r, new, "rpc", "veer_kv_compatible")
    except Exception:
        await new.kill()
        raise
    if len(compatible) != len(gpus(r.config)) or not all(compatible):  # every rank
        await new.kill()
        r.compat = {"weights": [], "kv": [KV_DIFFERS]}
        return None, KV_DIFFERS
    return new, None


async def cold(r: Router, inject: bool = True) -> None:
    """Freeze and export, kill old, start new in the attach role, map the live KV, inject, continue. Falls back
    as described in README.md, each step logged: KV not reusable -> keep the weights, allocate fresh KV
    (attach-weights); weights not reusable either -> free the keeper and start fresh. Continuations
    recompute in both fallbacks, as in `restart`."""
    r.translating = False
    from veer.xlate_plan import handoff_reasons
    if reasons := handoff_reasons(target_args(r.config, "attach")):
        r.compat = {"weights": [], "kv": reasons}
    records = await _freeze(r)
    before = await _checksums(r.engine, records) if r.config.get("verify_kv") else None
    r.interrupt()
    await r.engine.kill()
    r.phase("old_killed")
    level, why = _reuse(r)
    if level == "translate":
        level, why = "weights", "cold mode requested: " + why
    if level == "full":
        new, why = await _attach(r)
        if new is not None:
            await _prepare(r, new)
            return await _adopt(r, new, records, inject, before)
        level = "weights" if why == KV_DIFFERS else "none"
    if level == "weights":
        r.phase("fallback", to="attach-weights", reason=why)
        for gpu in gpus(r.config):  # the old KV: its layout does not fit this release
            for rec in _keeper_one(gpu, "get", key="pool/kv_cache")["value"]:
                _keeper_one(gpu, "free", id=rec[2])
        try:
            r.engine = await _start_new(r, "attach-weights")
        except (AssertionError, TimeoutError) as e:
            level, why = "none", f"attach-weights engine did not start: {e}"
    if level == "none":
        r.phase("fallback", to="fresh", reason=why)
        _keeper(r, "reset")  # every GPU
        r.engine = await _start_new(r, "fresh")
    r.release()
    r.phase("released")


async def ckpt(r: Router) -> None:
    """Restart and KV checkpointing (baseline). The old release keeps a copy of its KV pool in host DRAM (a pinned
    buffer set up at its start; the copy is assumed to be taken while serving, so only its last flush, at the freeze,
    is measured: phase kv_checkpointed). Freeze and export, flush, kill old; the new release starts like a restart
    (weights from storage, keeper freed), reloads the KV from DRAM into the same blocks (kv_reloaded, charged), and the
    running requests continue from their exact block tables without recomputation."""
    path = r.config.get("env", {}).get("VEER_KV_CKPT")
    assert path, "ckpt mode needs VEER_KV_CKPT (bench.run sets it)"
    records = await _freeze(r)
    r.phase("kv_checkpointed", seconds=round(max(await r.engine.call("rpc", "veer_kv_save")), 3))
    r.interrupt()
    await r.engine.kill()
    r.phase("old_killed")
    _keeper(r, "reset")  # every GPU: the new release loads its own weights, as in a restart
    new = await _start_new(r, "fresh")
    await new.call("utility", "veer_pin_all")  # no block is handed out before the requests' own are injected
    r.phase("kv_reloaded", seconds=round(max(await new.call("rpc", "veer_kv_load")), 3))
    for f in Path(path).parent.glob(Path(path).name + "-*"):  # the DRAM copy is no longer needed
        f.unlink()
    await _adopt(r, new, records, True, None)


async def cold_nokv(r: Router) -> None:
    """As `cold`, but without inject: weights are reused, KV is recomputed (ablation)."""
    await cold(r, inject=False)


async def shadow(r: Router, inject: bool = True) -> None:
    """Veer. Start the new release (attach role) beside the serving one, in the headroom the fixed KV pool
    leaves (static headroom: `num_gpu_blocks_override`), its GPU work in turns (`Gate`), and map the live KV into it, every block pinned
    (`_prepare`); wait for the switch; then the pause: freeze old, inject, unpin, release (metadata only); then
    detach and kill old. Translatable KV uses a private target pool and waves after the freeze.
    Other incompatibilities fall back to `cold`, as does a new release
    that cannot start. Every fallback is logged with its reason."""
    old = r.engine
    from veer.xlate_plan import handoff_reasons
    level, why = _reuse(r)
    role = "attach-translate" if level == "translate" else "attach"
    reasons = handoff_reasons(target_args(r.config, role))
    if reasons:
        r.compat = {"weights": [], "kv": reasons}
    level, why = _reuse(r)
    if level not in ("full", "translate"):
        r.phase("fallback", to="cold", reason=why)
        return await cold(r, inject)
    r.translating = level == "translate"
    if r.translating:
        _keeper(r, "put", key="pool/kv_cache_new", value=[])
    gate = r.config.get("prepare_gate", {})
    if gate is False:  # ablation only: no GPU turns, the new release starts beside the old one unpaced
        r.phase("prepare_ungated", reason="config prepare_gate: false")
        r.gate = None
    else:
        r.gate = Gate(r, old, len(gpus(r.config)), **gate)
    new = None
    try:
        new, why = await _attach(r)
        if new is not None:
            await _prepare(r, new)
    except Exception as e:
        if new is not None:
            await new.kill()
        new, why = None, f"preparation failed: {type(e).__name__}: {e}"
    finally:
        if r.gate is not None:
            r.gate.close()
        r.gate = None
    if new is None:
        if r.translating:
            _discard_translation(r)
        r.phase("fallback", to="cold", reason=why)
        return await cold(r, inject)
    await r.await_switch()
    if r.translating:
        try:
            await _finalize_translation(r, new)
        except Exception as e:
            await new.kill()
            _discard_translation(r)
            r.phase("fallback", to="cold", reason=f"pre-freeze preparation failed: {type(e).__name__}: {e}")
            return await cold(r, inject)
    if await _pause(r, old, new, inject):
        await _retire(r, old)


async def shadow_nokv(r: Router) -> None:
    """Dynamo-style shadow: weights reused, in-flight KV recomputed (inject off) — a baseline."""
    await shadow(r, inject=False)


async def _recover_released(r, old, new, error):
    """After release, retained router requests are the only recovery authority."""
    async with r.retirement_lock:
        if r.engine is not new:
            return
        await _recover_released_locked(r, old, new, error)


async def _recover_released_locked(r, old, new, error):
    r.hold()
    r.interrupt()
    r.on_first_token = None
    r.phase("fallback", to="replay", reason=f"post-release failure: {type(error).__name__}: {error}")
    cleanup = getattr(r, "xlate_cleanup", None)
    if cleanup is not None and not cleanup.done():
        cleanup.cancel()
        await asyncio.gather(cleanup, return_exceptions=True)
    r.xlate_cleanup = None
    await new.kill()
    if old is not new:
        await old.kill()
    r.retiring_old = None
    await r.drain_outputs()
    if not getattr(r, "translating", False):
        r.xlate_sources = []
        r.xlate_targets = [_keeper_one(g, "get", key="pool/kv_cache")["value"] for g in gpus(r.config)]
    replacement = await _replay_translation(r, new)
    r.engine = replacement
    r.release()
    r.phase("released", replayed=True)


async def _retire(r: Router, old) -> None:
    """Join cleanup; even a dead old worker cannot prevent process-group retirement."""
    r.retiring_old = old
    if getattr(r, "xlate_cleanup", None) is not None:
        try:
            await r.xlate_cleanup
            while r.stream_checks:
                await asyncio.gather(*r.stream_checks, return_exceptions=True)
            if getattr(r, "xlate_stream_error", None) is not None:
                raise r.xlate_stream_error
            r.xlate_cleanup = None
        except Exception as e:
            r.phase("xlate_cleanup_failed", reason=f"{type(e).__name__}: {e}", in_pause=False)
            await _recover_released(r, old, r.engine, e)
            r.phase("old_killed")
            return
    async with r.retirement_lock:
        await _retire_locked(r, old)


async def _retire_locked(r, old):
    try:
        if old.proc.poll() is None:
            t = time.monotonic()
            await _rpc(r, old, "veer_detach_kv")
            r.phase("old_detached", seconds=time.monotonic() - t, in_pause=False)
    except Exception as e:
        r.phase("old_detach_failed", reason=f"{type(e).__name__}: {e}", in_pause=False)
    finally:
        await old.kill()
    if getattr(r, "translating", False):
        for gpu, records in zip(gpus(r.config), r.xlate_sources):
            for rec in records:
                _keeper_one(gpu, "free", id=rec[2])
                r.phase("kv_allocation_freed", gpu=gpu, id=rec[2], bytes=rec[1])
    r.translating = False
    r.xlate_sources = []
    r.xlate_targets = []
    r.phase("old_killed")
    r.retiring_old = None


def _timeout(r) -> float:
    bound = float(r.config.get("pause_timeout_s", 60.0))
    assert bound > 0, "pause_timeout_s must be positive"
    return bound


async def _call(r, engine, kind, method, *args):
    return await asyncio.wait_for(engine.call(kind, method, *args), _timeout(r))


class PrebackOOM(RuntimeError):
    """Every rank replied; only private target allocation ran out of memory."""


async def _rpc(r: Router, engine, method: str, *args) -> list:
    """A missing rank is a failed handoff, even if all returned values look successful."""
    results = await _call(r, engine, "rpc", method, *args)
    assert isinstance(results, list) and len(results) == len(gpus(r.config)), f"{method}: missing rank results"
    if method == "veer_xlate_preback" and any(isinstance(x, dict) and x.get("preback_oom") for x in results):
        assert all(x is True or isinstance(x, dict) and (x.get("ok") is True or x.get("preback_oom"))
                   for x in results), f"{method}: {results}"
        raise PrebackOOM(f"{method}: all ranks drained: {results}")
    assert all(x is True or isinstance(x, dict) and x.get("ok") is True for x in results), f"{method}: {results}"
    return results


def _xlate_reserve():
    return int(os.environ.get("VEER_XLATE_RESERVE_MIB", "64")) << 20


def _signature(x):
    fields = ("source", "target", "source_chunks", "target_chunks")
    return [{k:v for k,v in x[f].items() if k != "scales"} if f in ("source", "target") else x[f] for f in fields]


def _wave_plan(opened: list[dict], blocks: list[int]):
    from veer.kvxlate import KVLayout, plan_waves
    budget = min(x["free_bytes"] for x in opened) - _xlate_reserve()
    for x in opened:
        growth = sum(x["target"]["allocation_bytes"]) - sum(x["source"]["allocation_bytes"])
        if growth > 0 and growth > budget:
            raise ValueError(f"full target pool needs {growth} extra bytes, budget is {budget}")
    assert all(_signature(x) == _signature(opened[0]) for x in opened), "ranks require different KV wave plans"
    assert all(x.get("source_extents", []) == opened[0].get("source_extents", []) for x in opened), "ranks require different source extents"
    x = opened[0]
    return plan_waves(KVLayout.from_dict(x["source"]), x["source_chunks"],
                      KVLayout.from_dict(x["target"]), x["target_chunks"], blocks, budget,
                      source_extents=x.get("source_extents", ())), budget


async def _prepare_translation(r, new):
    """All planning, device metadata and JIT compilation happen while old serves."""
    from veer.kvxlate import KVLayout
    from veer.kvxlate.waves import _chunk_uses
    from veer.xlate_plan import chunk_remap
    r.xlate_targets = [_keeper_one(g, "get", key="pool/kv_cache_new")["value"] for g in gpus(r.config)]
    r.xlate_prebacked = False
    t = time.monotonic()
    opened = await _rpc(r, new, "veer_xlate_open")
    r.phase("xlate_open", seconds=time.monotonic() - t, in_pause=False, read_only=True,
            free_bytes=[x["free_bytes"] for x in opened])
    r.xlate_opened = opened
    x = opened[0]
    src, dst = KVLayout.from_dict(x["source"]), KVLayout.from_dict(x["target"])
    remaps = [chunk_remap(KVLayout.from_dict(y["source"]), y["source_chunks"],
                          KVLayout.from_dict(y["target"]), y["target_chunks"]) for y in opened]
    r.xlate_remap = remaps[0]
    assert all(m == r.xlate_remap for m in remaps), "ranks disagree on chunk remap"
    if r.xlate_remap is not None:
        t = time.monotonic()
        prepared = await _rpc(r, new, "veer_remap_prepare", r.xlate_remap)
        r.phase("remap_prepare", seconds=time.monotonic()-t, in_pause=False, read_only=True,
                chunks=len(r.xlate_remap), parts=prepared)
        r.phase("xlate_planned", strategy="remap", peak_extra_bytes=0, waves=0, chunks=len(r.xlate_remap))
        return
    blocks = list(range(src.num_blocks))
    r.xlate_uses = []
    for layout, chunks in ((src,x["source_chunks"]),(dst,x["target_chunks"])):
        uses = {}
        for c, lo, hi in _chunk_uses(layout, chunks, blocks):
            a,b = uses.get(c,(lo,hi)); uses[c] = (min(a,lo),max(b,hi))
        r.xlate_uses.append(uses)
    for a, start, count in x.get("source_extents", ()):
        group = [(a,c) for c in range(start, start+count)]
        spans = [r.xlate_uses[0][c] for c in group if c in r.xlate_uses[0]]
        if spans:
            span = (min(lo for lo,hi in spans), max(hi for lo,hi in spans))
            r.xlate_uses[0].update({c: span for c in group})
    free = await _prepare_waves(r, new, [y["free_bytes"] for y in opened])
    await _fit_waves(r, new, free)


async def _prepare_waves(r, new, free):
    from veer.kvxlate import KVLayout
    from veer.xlate_plan import merge_waves
    opened = [{**x, "free_bytes": f} for x, f in zip(r.xlate_opened, free)]
    x = opened[0]
    src, dst = KVLayout.from_dict(x["source"]), KVLayout.from_dict(x["target"])
    plan, budget = _wave_plan(opened, list(range(src.num_blocks)))
    r.xlate_unmerged_waves = len(plan.waves)
    r.xlate_plan = merge_waves(plan, src, x["source_chunks"], dst, x["target_chunks"], budget)
    r.xlate_budget = budget
    prepared = await _rpc(r, new, "veer_xlate_prepare", [list(w.block_ids) for w in r.xlate_plan.waves],
                          bool(r.config.get("verify_kv")))
    r.xlate_prepared_free = [y["free_bytes"] for y in prepared]
    return r.xlate_prepared_free


async def _fit_waves(r, new, free, force=False):
    """Keep prepared tables while their peak plus reserve fits the current free bytes."""
    reserve = _xlate_reserve()
    while force or r.xlate_plan.peak_extra_bytes + reserve > min(free):
        force = False
        previous = r.xlate_budget
        try:
            free_after = await _prepare_waves(r, new, free)
        except ValueError as e:
            r.phase("xlate_replanned", in_pause=False, path="cold", budget_bytes=min(free)-reserve, reason=str(e))
            raise
        r.phase("xlate_replanned", in_pause=False, path="waves", previous_budget_bytes=previous,
                budget_bytes=r.xlate_budget, peak_extra_bytes=r.xlate_plan.peak_extra_bytes,
                waves=len(r.xlate_plan.waves))
        free = free_after
    r.xlate_budget = min(r.xlate_budget, min(free) - reserve)
    return free


async def _finalize_translation(r, new):
    """After await_switch, immediately before freeze: refresh headroom, then preback."""
    from veer.kvxlate import KVLayout
    from veer.kvxlate.waves import _chunks
    if r.xlate_remap is not None:
        return
    free = [y["free_bytes"] for y in await _rpc(r, new, "veer_xlate_memory")]
    await _fit_waves(r, new, free)
    while True:
        r.capture_serving_growth(refresh=True)
        free = [y["free_bytes"] for y in await _rpc(r, new, "veer_xlate_memory")]
        prepared = r.xlate_plan
        free = await _fit_waves(r, new, free)
        if r.xlate_plan is prepared:
            break
    reserve = _xlate_reserve()
    x = r.xlate_opened[0]
    src, dst = KVLayout.from_dict(x["source"]), KVLayout.from_dict(x["target"])
    target_bytes = sum(dst.allocation_bytes)
    growth = getattr(r, "serving_growth_bytes", None)
    budget = None if growth is None or len(growth) != len(free) else min(f-g-reserve for f,g in zip(free,growth))
    t = time.monotonic()
    preback_oom = False
    if budget is not None and target_bytes < budget:
        try:
            await _rpc(r, new, "veer_xlate_preback", sorted(_chunks(dst, x["target_chunks"])))
        except PrebackOOM as e:
            preback_oom = True
            free = [y["free_bytes"] for y in await _rpc(r, new, "veer_xlate_unback")]
            r.phase("xlate_preback_oom", reason=str(e), in_pause=False, free_bytes=free)
            free = await _fit_waves(r, new, free, force=True)
        else:
            r.xlate_prebacked = True
            r.xlate_deferred_chunks = tuple(sorted(_chunks(src, x["source_chunks"])))
    reason = ("full private target plus measured serving growth fits" if r.xlate_prebacked else
              "drained preback OOM; target backing released; in-pause waves retained" if preback_oom else
              "insufficient serving headroom; in-pause waves retained" if growth is not None else
              "no measured serving peak; in-pause waves retained")
    r.phase("xlate_preback", in_pause=False, enabled=r.xlate_prebacked, reason=reason,
            seconds=time.monotonic()-t, target_bytes=target_bytes, budget_bytes=budget,
            reserve_bytes=reserve, serving_growth_bytes=growth, free_bytes=free)
    r.phase("xlate_planned", strategy="translate", path="preback" if r.xlate_prebacked else "waves",
            blocks=src.num_blocks, budget_bytes=r.xlate_budget,
            peak_extra_bytes=target_bytes if r.xlate_prebacked else r.xlate_plan.peak_extra_bytes,
            waves=len(r.xlate_plan.waves), unmerged_waves=r.xlate_unmerged_waves, prebacked=r.xlate_prebacked)


def _slice_plan(r, blocks):
    """Filter the precomputed worst-case plan; no planner runs during the pause."""
    from bisect import bisect_left
    from veer.kvxlate import Wave
    live = set(blocks)
    if getattr(r, "xlate_prebacked", False):
        return [(i, Wave(ids, (), ())) for i, w in enumerate(r.xlate_plan.waves)
                if (ids := tuple(b for b in w.block_ids if b in live))]
    def dead(uses):
        return {c for c,(lo,hi) in uses.items() if (i:=bisect_left(blocks,lo)) == len(blocks) or blocks[i] > hi}
    dead_src, dead_dst = map(dead, r.xlate_uses)
    waves = [(-1, Wave((),(),tuple(sorted(dead_src))))]
    for i,w in enumerate(r.xlate_plan.waves):
        waves.append((i,Wave(tuple(b for b in w.block_ids if b in live),
                             tuple(c for c in w.target_chunks if c not in dead_dst),
                             tuple(c for c in w.source_chunks if c not in dead_src))))
    waves.append((-1,Wave((),tuple(sorted(dead_dst)),())))
    return [(i,w) for i,w in waves if w.block_ids or w.target_chunks or w.source_chunks]


async def _translate(r: Router, new, records: list[dict]) -> list[dict]:
    prebacked = getattr(r, "xlate_prebacked", False)
    r.xlate_dropped = not prebacked
    start = time.monotonic()
    try:
        if r.xlate_remap is not None:
            await _rpc(r, r.engine, "veer_xlate_source", True)
        else:
            await _rpc(r, r.engine, "veer_xlate_source" if prebacked else "veer_drop_kv")
    except Exception:
        r.old_rpc_failed = True
        raise
    checked = time.monotonic()
    await _rpc(r, new, "veer_xlate_check_source")
    r.phase("xlate_source_check", seconds=time.monotonic() - start, in_pause=True, dropped=not prebacked,
            source_rpc_s=checked-start, check_rpc_s=time.monotonic()-checked)
    if r.xlate_remap is not None:
        r.xlate_release_dispatched = True
        t = time.monotonic()
        results = await _rpc(r, new, "veer_xlate_release", [], True)
        release_rpc_s = time.monotonic() - t
        parts = {key: max((x.get(key,0.0) for x in results if isinstance(x,dict)), default=0.0)
                 for key in ("access_s", "commit_s")}
        r.phase("xlate_remap", in_pause=True, seconds=release_rpc_s, import_s=0.0, map_s=0.0, **parts)
        r.phase("xlate_done", strategy="remap", waves=0, chunks=len(r.xlate_remap), bytes_copied=0,
                release_rpc_s=release_rpc_s, seconds=time.monotonic()-start, in_pause=True, **parts)
        return records
    blocks = sorted({b for x in records for g in (x["blocks"], *x["more"]) for b in g})
    group_map = (getattr(r, "xlate_opened", None) or [{}])[0].get("group_map")
    owners = None
    if group_map is not None:  # grouped KV pages (veer/kvxlate/grouped.py): every block moves with its owner group
        from veer.kvxlate import grouped
        assert all(x.get("group_map") == group_map for x in r.xlate_opened), "ranks disagree on KV group order"
        owners = grouped.owners(records, len(group_map))
    waves = _slice_plan(r, blocks)
    r.phase("xlate_copy_plan", blocks=len(blocks), budget_bytes=r.xlate_budget, prebacked=prebacked,
            peak_extra_bytes=r.xlate_plan.peak_extra_bytes, waves=len(waves))
    start = time.monotonic()
    for i, (prepared_index, wave) in enumerate(waves):
        t = time.monotonic()
        if owners is None:
            results = await _rpc(r, new, "veer_xlate_copy", prepared_index, wave.block_ids, wave.target_chunks)
        else:
            results = await _rpc(r, new, "veer_xlate_copy", prepared_index, wave.block_ids, wave.target_chunks,
                                 [[b, owners[b]] for b in wave.block_ids])
        copied = time.monotonic()
        release_start = time.monotonic()
        released = []
        if not prebacked:
            r.xlate_release_dispatched = True
            released = await _rpc(r, new, "veer_xlate_release", wave.source_chunks)
        end = time.monotonic()
        parts = {key: max((x.get(key,0.0) for x in results if isinstance(x,dict)), default=0.0)
                 for key in ("import_s", "map_s", "zero_s", "kernel_s")}
        parts["release_s"] = max((x.get("release_s",0.0) for x in released if isinstance(x,dict)), default=0.0)
        r.phase("xlate_wave", wave=i, blocks=len(wave.block_ids), bytes=sum(x["bytes"] for x in results),
                seconds=end - t, copy_rpc_s=copied - t, **parts, rank_parts=results,
                release_rpc_s=0.0 if prebacked else end - release_start, in_pause=True,
                created_chunks=len(wave.target_chunks), released_chunks=len(wave.source_chunks),
                free_before_release=[x.get("free_bytes") for x in results],
                free_after_release=[x.get("free_bytes") if isinstance(x,dict) else None for x in released])
    if not prebacked:
        await _rpc(r, new, "veer_xlate_close")
    r.phase("xlate_done", strategy="translate" if owners is None else "translate-pages", waves=len(waves),
            blocks=len(blocks), seconds=time.monotonic()-start, in_pause=True, verify_kv=bool(r.config.get("verify_kv")))
    if group_map is not None:  # the new release lists the KV cache groups in its own order
        records = grouped.reorder(records, group_map)
    return records


async def _release_translation(r: Router, new) -> None:
    """After router release, drop source imports/chunks once; join before retire."""
    t = time.monotonic()
    r.xlate_release_dispatched = True
    r.phase("xlate_release_dispatched", in_pause=False, chunks=len(r.xlate_deferred_chunks))
    if r.retiring_old is not None:
        r.xlate_dropped = True
        await _rpc(r, r.retiring_old, "veer_drop_kv")
    dropped = time.monotonic()
    await _rpc(r, new, "veer_xlate_release", r.xlate_deferred_chunks)
    released = time.monotonic()
    await _rpc(r, new, "veer_xlate_finish")
    r.phase("xlate_source_released", in_pause=False, chunks=len(r.xlate_deferred_chunks),
            old_drop_rpc_s=dropped - t, release_rpc_s=released - dropped, close_rpc_s=time.monotonic() - released,
            seconds=time.monotonic() - t)


def _discard_translation(r: Router) -> None:
    for gpu in gpus(r.config):
        saved = getattr(r,"xlate_targets",None)
        records = saved[gpus(r.config).index(gpu)] if saved is not None else _keeper_one(gpu,"get",key="pool/kv_cache_new")["value"]
        for rec in records:
            _keeper_one(gpu, "free", id=rec[2])
        _keeper_one(gpu, "put", key="pool/kv_cache_new", value=[])


async def _publish_translation(r: Router, new) -> None:
    r.xlate_publish_dispatched = True
    await _rpc(r, new, "veer_xlate_publish")


async def _replay_translation(r: Router, new):
    """The failed executor has been killed and the old KV will not be resumed."""
    await new.kill()
    _discard_translation(r)
    for gpu, records in zip(gpus(r.config), r.xlate_sources):
        for rec in records:
            _keeper_one(gpu, "free", id=rec[2])
            r.phase("kv_allocation_freed", gpu=gpu, id=rec[2], bytes=rec[1])
    r.translating = False
    r.xlate_sources = []
    r.xlate_targets = []
    try:
        return await _start_new(r, "attach-weights")
    except Exception as e:
        r.phase("fallback", to="fresh", reason=f"attach-weights replay failed: {e}")
        _keeper(r, "reset")
        return await _start_new(r, "fresh")
