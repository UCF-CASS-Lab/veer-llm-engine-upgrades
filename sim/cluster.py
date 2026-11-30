"""N instances behind one router: the event loop, each instance's upgrade life cycle and the rollout controller that
upgrades k instances at a time. A run ends as the real runs end
(README.md): sending stops `after` s after the switch and at least `after_upgrade` s after the
last instance is upgraded (no upgrade: `steady_after` s after the release event); then the run waits at most `cut` s
for every request's first token, or, without `cut`, up to 900 s for every request to finish.
With `finish` (s), the load goes on at the same rate until every request sent before then has finished (at most `finish`
s): a request cut mid-output would be scored on its first tokens only, and stopping the load would flatter the last
ones. The later requests are recorded but lie outside every scored window.
The release event is at `prepare_at` for Veer and at `trigger` for the other methods, as in bench.run."""

import heapq
import itertools
import math
from collections import defaultdict, deque

import numpy as np

from sim import router
from sim.instance import Instance, Request, hashes, restart
from sim.interconnect import Link
from sim.trace import arrivals, out_ids


def cost(cal: dict, mode: str, load: float | None, key: str) -> float:
    """A measured upgrade cost of `mode` at `load`, linear between the measured loads (clipped at the ends)."""
    pts = sorted((e["load"] or 0.0, e[key]) for e in cal["phases"] if e["mode"] == mode)
    assert pts, f"the calibration has no {mode} runs"
    return float(pts[0][1]) if load is None or len(pts) == 1 else float(np.interp(load, *zip(*pts)))


def turns(cal: dict, load: float | None, prep: float):
    """Veer's GPU turns at `load`: the measured schedule of the nearest load, its gaps between turns stretched
    so that the preparation takes `prep` (the turns' GPU work does not depend on the load). Yields gap, turn, ..."""
    e = min((e for e in cal["phases"] if e["mode"] == "shadow"), key=lambda e: abs((e["load"] or 0) - (load or 0)))
    busy = sum(d for _, d in e["turns"])
    s, end = (prep - busy) / (e["prep_s"] - busy), 0.0
    for a, d in e["turns"]:
        yield (a - end) * s, d
        end = a + d
    yield (e["prep_s"] - end) * s, 0.0


TBT_BUCKETS = 400  # time between tokens, log-spaced from 1 ms to 100 s: neighbouring buckets 2.9% apart
BIN_S, TOK_BIN_S = 1.0, 0.1  # compact records: time bins of the time-between-tokens histogram and of tokens


def tbt_bucket(gap: float) -> int:
    return min(TBT_BUCKETS - 1, max(0, int((math.log10(max(gap, 1e-3)) + 3) * TBT_BUCKETS / 5)))


def bucket_s(b: int) -> float:
    """A bucket's time between tokens (its geometric middle)."""
    return 10 ** ((b + 0.5) * 5 / TBT_BUCKETS - 3)


class Cluster:
    """`records: compact` (fleets) keeps per request only its send, first and last token, token count and longest gap,
    and per second the tokens delivered and a histogram of the time between tokens; `full` keeps every token."""

    def __init__(self, cfg: dict, cal: dict, reqs: list[dict], rate: float, agents: int):
        self.cfg, self.cal, self.reqs, self.t = cfg, cal, reqs, cfg["timing"]
        self.inst = [Instance(i, cal, self._emit) for i in range(cfg["instances"])]
        for x in self.inst:
            x.rng.seed(cfg["seed"] * 1_000_003 + x.i)
        self.links = [Link(**cfg["link"]) for _ in self.inst] if cfg["mode"] in ("migrate", "llumnix") else []
        self.recomputed = 0  # replayed or migrated-then-recomputed requests: tokens whose KV was lost
        self.q, self.seq, self.now = [], itertools.count(), 0.0
        self.held: deque[Request] = deque()  # at the router: no instance admits
        self.records, self.phases, self.busy, self.draining = [], [], set(), {}
        self.until, self.no_first, self.open, self.groups_left, self.switch = math.inf, 0, 0, [], None
        self.early = 0  # open requests sent before `until` (with `finish`, the run waits for them)
        self.compact = cfg.get("records") == "compact"
        self.tokens = defaultdict(int)  # compact: tenth of a second -> tokens delivered
        self.tbt = defaultdict(int)  # compact: (second, bucket) -> gaps ending then
        if agents:
            # the sessions in order, then again from the first (pass k, salted with k), as the open loop's records
            self.sessions = ((sess, k) for k in itertools.count() for sess in reqs)
            for k in range(agents):  # agent k starts k / N seconds after t0: one per second per instance, as one real
                self._at(k / len(self.inst), self._agent)  # instance's agents start; a fleet's are all running within seconds
        else:
            self.arr = arrivals(len(reqs), rate, cfg["seed"])
            t, i, k = next(self.arr)
            self._at(t, self._arrive, i, k)
        self.release_at = (self.t["prepare_at"] if cfg["mode"] == "shadow" else self.t["trigger"], next(self.seq))
        heapq.heappush(self.q, (*self.release_at, self._release, ()))

    # --- events ------------------------------------------------------------------------------------------------
    def _at(self, t: float, fn, *args) -> None:
        heapq.heappush(self.q, (t, next(self.seq), fn, args))

    def run_to_release(self) -> None:
        """Every event before the release event. Up to it, a run does not depend on its method or k (sim.run.group)."""
        while self.q and self.q[0][:2] < self.release_at:
            self.now, _, fn, args = heapq.heappop(self.q)
            fn(*args)

    def adopt(self, cfg: dict) -> None:
        """Continue as the run of `cfg` (another method, k or length; the same fleet, load, seed and release time)."""
        self.cfg, self.t = cfg, cfg["timing"]
        self.links = [Link(**cfg["link"]) for _ in self.inst] if cfg["mode"] in ("migrate", "llumnix") else []

    def run(self) -> list[dict]:
        while self.q:
            self.now, _, fn, args = heapq.heappop(self.q)
            fn(*args)
            waiting, limit = ((self.early, self.t["finish"]) if "finish" in self.t else
                              (self.no_first, self.t["cut"]) if "cut" in self.t else (self.open, 900.0))
            if self.now >= self.until and (waiting == 0 or self.now >= self.until + limit):
                break
        for rec in self.records:
            if rec["status"] == "running":
                rec["status"] = "cut"
        return self.records

    def _phase(self, x: Instance | None, name: str, **kw) -> None:
        self.phases.append({"phase": name, "t": self.now, **({"instance": x.i} if x else {}), **kw})

    # --- requests ----------------------------------------------------------------------------------------------
    def _arrive(self, i: int, k: int) -> None:
        """Open loop: record i, sent again from the first record on (pass k + 1) as loadgen.run does."""
        if self.now < self.until or "finish" in self.t:
            src = self.reqs[i]
            self._send(src["request_id"] + (f".p{k}" if k else ""), src["prompt_token_ids"], src["max_tokens"], salt=k)
            t, i, k = next(self.arr)
            self._at(t, self._arrive, i, k)

    def _send(self, rid: str, tokens: list[int], n_out: int, out: list[int] | None = None, salt: int = 0, **kw) -> Request:
        """A new client request with its record (the format of loadgen.jsonl.gz, or compact)."""
        rec = {"id": rid, "t_send": self.now, "prompt_len": len(tokens), "max_tokens": n_out, "status": "running", **kw,
               **({"first": None, "last": None, "n": 0, "gap": 0.0} if self.compact else {"events": []})}
        self.records.append(rec)
        self.no_first += 1
        self.open += 1
        self.early += self.now < self.until
        r = Request(rid, tokens, n_out, rec, out, salt)
        self._dispatch(r)
        return r

    def _dispatch(self, r: Request) -> None:
        r.keys = r.keys if r.keys is not None else hashes(r.tokens, self.cal["block_size"], r.salt)
        x = router.pick(self.inst, r.keys)
        if x is None:
            self.held.append(r)
        else:
            x.add(r, self.now)
            self._kick(x)

    def _flush(self) -> None:
        held, self.held = self.held, deque()
        for r in held:
            self._dispatch(r)

    def _agent(self) -> None:
        """A closed-loop agent: one session after another, each call sent when the previous one has finished."""
        if self.now < self.until or "finish" in self.t:
            s, k = next(self.sessions)
            self._call(s, k, 0, [])

    def _call(self, s: dict, k: int, c: int, context: list[int]) -> None:
        if c == len(s["calls"]):
            return self._agent()
        if self.now >= self.until and "finish" not in self.t:
            return
        new, n_out = s["calls"][c]
        sid = s["request_id"] + (f".p{k}" if k else "")
        rid, tokens = f"{sid}.{c}", context + list(new)
        out = out_ids(rid, n_out)
        self._send(rid, tokens, n_out, out, salt=k, session=sid, call=c).on_finish = \
            lambda: self._call(s, k, c + 1, tokens + out)

    def _emit(self, rs: list[Request], t: float) -> None:
        """One step's tokens, one per request in `rs`, reached their clients at `t`."""
        if not self.compact:
            for r in rs:
                if not r.rec["events"]:
                    self.no_first -= 1
                r.rec["events"].append([t, 1])
            return
        sec, buckets = int(t / BIN_S), {}  # requests that also emitted in the previous step share one gap
        self.tokens[int(t / TOK_BIN_S)] += len(rs)
        for r in rs:
            rec = r.rec
            last = rec["last"]
            rec["last"] = t
            rec["n"] += 1
            if last is None:
                rec["first"] = t
                self.no_first -= 1
                continue
            gap = t - last
            if gap > rec["gap"]:
                rec["gap"] = gap
            b = buckets.get(last)
            if b is None:  # tbt_bucket, inline
                b = int((math.log10(gap) + 3) * TBT_BUCKETS / 5) if gap > 1e-3 else 0
                buckets[last] = b = b if b < TBT_BUCKETS else TBT_BUCKETS - 1
            self.tbt[(sec, b)] += 1

    # --- engines -----------------------------------------------------------------------------------------------
    def _kick(self, x: Instance) -> None:
        if x not in self.busy:
            d = x.step(self.now)
            if d is not None:
                self.busy.add(x)
                self._at(self.now + d, self._step_end, x)

    def _step_end(self, x: Instance) -> None:
        """The next step starts before a session's next call is sent: a client sends it once its last token has
        arrived, and by then the engine has moved on."""
        self.busy.discard(x)
        finished = x.end_step(self.now)
        for r in finished:
            r.rec["status"] = "ok"
            self.open -= 1
            self.early -= r.rec["t_send"] < self.until
        self._drained(x)
        self._kick(x)
        for r in finished:
            if r.on_finish:
                r.on_finish()

    def _drained(self, x: Instance) -> None:
        if x in self.draining and not x.running and not x.waiting:
            self._resume(self.draining.pop(x))

    # --- upgrades ----------------------------------------------------------------------------------------------
    def _release(self) -> None:
        """The release event: the rollout controller upgrades k instances at a time, the next group once every
        instance of the previous one serves the new release (no upgrade: only marks the time)."""
        if self.cfg["mode"] == "steady":
            self._phase(None, "trigger", mode="steady")
            self.switch = self.now
            return self._close(self.now + self.t.get("steady_after", self.t["after"]))
        k = self.cfg["k"]
        self.groups_left = [self.inst[j:j + k] for j in range(0, len(self.inst), k)]
        self._next_group()

    def _next_group(self) -> None:
        group = self.groups_left.pop(0)
        self.pending = set(group)
        for x in group:
            self._resume(self._upgrade(x))

    def _resume(self, life) -> None:
        """Run an upgrade's life cycle to its next wait: a duration, or an instance whose drain it waits for."""
        d = next(life, None)
        if isinstance(d, Instance):
            self.draining[d] = life
            self._drained(d)
        elif d is not None:
            self._at(self.now + d, self._resume, life)

    def _close(self, until: float) -> None:
        self.until = until
        self._at(until, lambda: None)  # the run checks its end at these moments
        self._at(until + self.t.get("finish", self.t.get("cut", 900.0)), lambda: None)

    def _c(self, key: str) -> float:
        """A measured cost; KV migration, and KV checkpointing without runs of its own in the calibration, restart like
        restart and replay."""
        mode = self.cfg["mode"]
        if mode in ("migrate", "llumnix") or (mode == "ckpt" and not self._measured_ckpt()):
            mode = "restart"
        return cost(self.cal, mode, self.cfg["workload"].get("load"), key)

    def _measured_ckpt(self) -> bool:
        return any(e["mode"] == "ckpt" for e in self.cal["phases"])

    def _serve(self, x: Instance) -> None:
        self._phase(x, "released")
        x.admitting = x.stepping = True
        self._flush()
        self._kick(x)

    def _upgrade(self, x: Instance):
        """One instance's upgrade, yielding the measured durations it waits for.
        Veer: prepares beside the old release, which stops for each of the new release's GPU turns and runs
        `slowdown` times slower between them; pauses; continues with the same queues and cache (without the prefix
        cache's unheld blocks if the calibration's `switch_keeps_cache` is false); the old release exits. Drain and restart: admits nothing, finishes every request,
        starts the new release. Restart and replay: kills the old release; each request is re-sent with what it
        delivered and recomputed. Restart and migrate KV: each running request's KV goes to the instance the router
        picks and it continues there without recompute (recomputed if the target has no room); then a restart.
        Llumnix: queued requests go to other instances at once, running ones migrate live (`_migrate_live`), and the
        instance restarts once it is empty; with no instance outside its wave to migrate to, it checkpoints instead (below).
        Restart with KV checkpointing: restart and replay, except that the running
        requests' KV is copied to host memory before the kill and back after the start-up, over each GPU's host link
        (`host_link`: GB/s per GPU and GPUs per instance, an assumption), and they continue without recompute."""
        mode = self.cfg["mode"]
        self._phase(x, "trigger", mode=mode)
        if mode == "shadow":
            x.slow = self._c("slowdown")
            if self.cal.get("use_noise", {}).get("prep"):  # the measured per-step distribution of the nearest load
                load = self.cfg["workload"].get("load") or 0
                x.slow_q = min((e for e in self.cal["phases"] if e["mode"] == "shadow"),
                               key=lambda e: abs((e["load"] or 0) - load)).get("slow_q")
            for gap, turn in turns(self.cal, self.cfg["workload"].get("load"), self._c("prep_s")):
                yield gap
                if turn:
                    x.stepping = False  # a step in flight ends first, as at the real step boundary
                    yield turn
                    x.stepping = True
                    self._kick(x)
            self._phase(x, "prepared")
            x.slow, x.slow_q = 1.0, None
        self._phase(x, "hold")
        self.switch = self.now if self.switch is None else self.switch
        x.admitting = False
        if mode == "shadow":
            x.stepping = False
            yield self._c("pause_s")
            if not self.cal.get("switch_keeps_cache", True):
                x.drop_cache()
            self._serve(x)
            yield self._c("retire_s")
            self._phase(x, "old_killed")
        else:
            if mode == "llumnix" and not any(y.admitting for y in self.inst if y not in self.pending):
                # no instance outside this wave to migrate to (all upgraded at once): checkpoint the KV to host
                # memory and reload it after the restart, as KV checkpointing does
                self._phase(x, "no_target")
                return (yield from self._checkpoint(x))
            if mode == "llumnix":
                for r in list(x.waiting):  # no KV yet: re-routed
                    x.out -= r.remaining()
                    self._dispatch(r)
                x.waiting.clear()
                for r in list(x.running):
                    self._migrate_live(x, r, 0)
            if mode in ("drain", "llumnix"):
                yield x
                self._phase(x, "drained")
            if mode == "ckpt":
                return (yield from self._checkpoint(x))
            ctx = {r: r.computed for r in x.running}
            reqs = x.take_all()
            self._phase(x, "old_killed")
            x.stepping = False
            for r in reqs:
                y = router.pick(self.inst, r.keys) if mode == "migrate" and ctx.get(r) else None
                if y is not None and len(y.ref) + -(-ctx[r] // y.bs) <= y.n_blocks:
                    self._at(self.links[x.i].send(self.now, ctx[r] * self.cal["kv_bytes_per_token"]), self._land, r, y, ctx[r])
                else:
                    self.recomputed += ctx.get(r, 0)
                    restart(r)
                    self._dispatch(r)
            yield self._c("startup_s")
            self._serve(x)
        self._done(x)

    def _done(self, x: Instance) -> None:
        self._phase(x, "upgrade_done")
        self.pending.discard(x)
        if not self.pending:
            if self.groups_left:
                self._next_group()
            else:
                self._close(max(self.switch + self.t["after"], self.now + self.t.get("after_upgrade", 0.0)))

    def _checkpoint(self, x: Instance):
        """Restart with KV checkpointing (see `_upgrade`): the old release stops at a step boundary, its running
        requests' KV goes to host memory (each GPU copies its share), the old release is killed and the new one starts;
        their KV comes back and they continue where they stopped. Queued requests had no KV: re-sent, as on a restart.
        With checkpointing runs in the calibration, their measured times (copy out and kill, start-up, copy back);
        else the copy at the assumed host link and restart's start-up."""
        x.stepping = False
        ctx = {r: r.computed for r in x.running if r.computed}
        # checkpointing's own measured costs, also for KV migration without a target
        c = (lambda key: cost(self.cal, "ckpt", self.cfg["workload"].get("load"), key)) if self._measured_ckpt() else self._c
        if self._measured_ckpt():
            save, restore = c("save_s"), c("restore_s")
        else:
            h = self.cfg["host_link"]
            save = restore = sum(ctx.values()) * self.cal["kv_bytes_per_token"] / h["gpus"] / (h["gbyte_s"] * 1e9)
        self._phase(x, "checkpoint", tokens=sum(ctx.values()), copy_s=round(save, 4))
        yield save
        reqs = x.take_all()
        self._phase(x, "old_killed")
        for r in reqs:
            if r not in ctx:
                restart(r)
                self._dispatch(r)
        yield c("startup_s")
        yield restore
        x.admitting = x.stepping = True
        for r in ctx:
            if not x.install(r, ctx[r]):  # the new release has the same pool: only a full one sends it back
                self.recomputed += ctx[r]
                restart(r)
                self._dispatch(r)
        self._serve(x)
        self._done(x)

    def _migrate_live(self, x: Instance, r: Request, sent: int) -> None:
        """One stage of Llumnix's live migration of `r` from `x`: copy the KV computed since the last stage while `r`
        keeps decoding; once what is left fits in one block, stop `r`, copy the rest and continue on the target. A
        request still in prefill waits until it decodes; one that finished needs nothing; without a target with room
        it stays and finishes on `x`. (The target's blocks are not reserved during the stages.)"""
        if not r.running:
            return
        if r.computed < r.context:
            return self._at(self.now + 0.05, self._migrate_live, x, r, sent)
        y = router.pick(self.inst, r.keys)
        if y is None:
            return
        todo = r.computed - sent
        if todo > x.bs:  # pre-copy: r keeps decoding meanwhile
            done = self.links[x.i].send(self.now, todo * self.cal["kv_bytes_per_token"])
            return self._at(done, self._migrate_live, x, r, r.computed)
        ctx = r.computed  # stop and copy the last block
        x.running.remove(r)
        x.batch = [(q, n) for q, n in x.batch if q is not r]  # its step in flight no longer counts for r
        r.running = False
        x.out -= r.remaining()
        x._free(r)
        self._at(self.links[x.i].send(self.now, max(todo, 1) * self.cal["kv_bytes_per_token"]), self._land, r, y, ctx)
        self._drained(x)

    def _land(self, r: Request, y: Instance, ctx: int) -> None:
        """A migrated request's KV has arrived: it continues on `y`, or is recomputed if `y` has no room now."""
        r.computed = 0
        if not y.install(r, ctx):
            restart(r)
            return self._dispatch(r)
        self._kick(y)
