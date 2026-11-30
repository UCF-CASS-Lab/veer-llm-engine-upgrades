"""One vLLM engine (README.md): waiting and running queues, a token budget per iteration filled
with decode tokens and prefill chunks, KV blocks with a prefix cache, preemption by recompute, and asynchronous
scheduling (the real runs' setting): step i + 1 is planned when step i starts, so a request that arrives during
step i joins step i + 2 at the earliest, unless nothing was running."""

import itertools
import random
from collections import OrderedDict, deque

from sim.perf import step_time

_anon = itertools.count()


def hashes(tokens: list[int], bs: int, salt: int = 0) -> list[int]:
    """Chained hashes of the full blocks of `tokens`, as vLLM's prefix cache keys them. `salt` starts the chain: a
    replayed record (pass > 0) is a new conversation that shares no cached block with its earlier passes."""
    out, h = [], salt
    for i in range(0, len(tokens) - bs + 1, bs):
        h = hash((h, tuple(tokens[i:i + bs])))
        out.append(h)
    return out


class Request:
    """A request (or one call of a session). `rec` is its client record, in the format of loadgen.jsonl.gz.
    `tokens` is the prompt; a replayed or preempted request's prompt includes the tokens already delivered."""

    def __init__(self, rid: str, tokens: list[int], n_out: int, rec: dict, out_ids: list[int] | None = None, salt: int = 0):
        self.rid, self.tokens, self.n_out, self.rec, self.out_ids, self.salt = rid, tokens, n_out, rec, out_ids, salt
        self.context = len(tokens)  # the prompt's length, kept as a field: read in every step
        self.done = 0  # output tokens delivered
        self.computed = 0  # tokens with KV on the current engine
        self.blocks: list = []
        self.keys: list[int] | None = None  # prompt block hashes, computed once per prompt
        self.running = False
        self.on_finish = None  # session: issue the next call
        self.t_arr = 0.0  # arrival at the instance

    def remaining(self) -> int:
        return max(0, self.context - self.computed) + self.n_out - self.done


def restart(r: Request) -> None:
    """Recompute from scratch (preemption, replay): the tokens delivered so far join the prompt."""
    r.tokens = r.tokens + (r.out_ids[:r.done] if r.out_ids else [-1] * r.done)
    r.context = len(r.tokens)
    r.out_ids = r.out_ids[r.done:] if r.out_ids else None
    r.n_out -= r.done
    r.done, r.keys = 0, None


class Instance:
    def __init__(self, i: int, cal: dict, emit):
        self.i, self.cal, self.emit = i, cal, emit  # emit(requests, time): one token of each reached its client
        self.bs, self.n_blocks = cal["block_size"], cal["blocks"]
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.ref: dict = {}  # block key -> holders; prefix-cache keys stay at 0 holders until evicted
        self.lru: OrderedDict = OrderedDict()
        self.admitting, self.stepping, self.slow = True, True, 1.0
        self.slow_q = None  # Veer's preparation: real over predicted step times between turns (sampled)
        # the same for steps without an upgrade, by decode-only or with a prefill (if the version uses it)
        self.noise = cal["noise"] if cal.get("use_noise", {}).get("step") else None
        self.noise_prefill_only = cal.get("use_noise", {}).get("step") == "prefill"
        self.rng = random.Random(i)  # the cluster seeds it from the run's seed
        self.batch: list = []
        self.started = self.ended = -1.0  # the last step's start and end
        self.out = 0  # tokens still to compute for its running and waiting requests (router), kept up to date

    # --- KV blocks -------------------------------------------------------------------------------------------
    def cached_prefix(self, keys: list[int]) -> int:
        return next((n for n, k in enumerate(keys) if k not in self.ref), len(keys))

    def _alloc(self, r: Request, tokens: int) -> bool:
        need = -(-tokens // self.bs) - len(r.blocks)
        while len(self.ref) + need > self.n_blocks and self.lru:
            del self.ref[self.lru.popitem(last=False)[0]]
        if len(self.ref) + need > self.n_blocks:
            return False
        for _ in range(max(0, need)):
            k = ("a", next(_anon))
            self.ref[k] = 1
            r.blocks.append(k)
        return True

    def _free(self, r: Request) -> None:
        for k in r.blocks:
            self.ref[k] -= 1
            if self.ref[k] == 0:
                if isinstance(k, tuple):
                    del self.ref[k]
                else:
                    self.lru[k] = None
        r.blocks, r.computed = [], 0

    def _register(self, r: Request, keys: list[int]) -> None:
        """Full blocks become prefix-cache entries (unless the same content is already cached)."""
        for n, h in enumerate(keys[:len(r.blocks)]):
            k = r.blocks[n]
            if isinstance(k, tuple) and h not in self.ref:
                self.ref[h] = self.ref.pop(k)
                r.blocks[n] = h

    def drop_cache(self) -> None:
        """Veer's switch as the new release receives it (sim/platforms SWITCH_KEEPS_CACHE): the running requests'
        KV, injected as their private blocks, and an empty prefix cache. A moved request continues on its KV, but
        once it finishes its session's next call finds nothing cached and recomputes its whole prompt."""
        for r in self.running:
            r.blocks = [("a", next(_anon)) for _ in r.blocks]
        self.ref = {k: 1 for r in self.running for k in r.blocks}
        self.lru.clear()

    def take_all(self) -> list[Request]:
        """The engine stops: its requests, running first, and an empty engine and cache."""
        out = self.running + list(self.waiting)
        for r in out:
            r.blocks, r.computed, r.running = [], 0, False
        self.running, self.batch, self.out = [], [], 0
        self.waiting.clear(), self.ref.clear(), self.lru.clear()
        return out

    # --- scheduling --------------------------------------------------------------------------------------------
    def add(self, r: Request, now: float) -> None:
        r.t_arr = now
        self.waiting.append(r)
        self.out += r.remaining()

    def outstanding(self) -> int:
        return self.out

    def install(self, r: Request, ctx: int) -> bool:
        """A request arrives with its KV already computed (KV migration): running at once, or False without room."""
        if not self.admitting or not self._alloc(r, ctx):
            self._free(r)
            return False
        r.computed, r.running = ctx, True
        self.running.append(r)
        self.out += r.remaining()
        return True

    def _preempt(self) -> Request:
        r = self.running.pop()
        r.running = False
        before = r.remaining()
        self._free(r)
        restart(r)
        self.out += r.remaining() - before
        self.waiting.appendleft(r)
        return r

    def step(self, now: float) -> float | None:
        """Schedule one iteration starting at `now`; its duration, or None with nothing to do."""
        if not self.stepping:
            return None
        bs, budget, batch, planned = self.bs, self.cal["max_batched_tokens"], [], bool(self.running)
        for r in list(self.running):
            if budget == 0 or not r.running:
                continue
            c = r.computed
            n = 1 if c >= r.context else min(r.context - c, budget)
            if -(-(c + n) // bs) > len(r.blocks):  # a new block (most steps need none)
                while not self._alloc(r, c + n):
                    if self._preempt() is r:
                        break
                if not r.running:
                    continue
            batch.append((r, n))
            budget -= n
        while self.waiting and budget > 0 and len(self.running) < self.cal["max_seqs"]:
            r = self.waiting[0]
            if planned and self.started < r.t_arr < self.ended:
                break  # arrived after this step was planned
            r.keys = r.keys if r.keys is not None else hashes(r.tokens, self.bs, r.salt)
            before = r.remaining()
            hit = self.cached_prefix(r.keys)
            for k in r.keys[:hit]:
                self.ref[k] += 1
                self.lru.pop(k, None)
            r.blocks, r.computed = list(r.keys[:hit]), min(hit * self.bs, r.context - 1)
            n = min(r.context - r.computed, budget)
            if not self._alloc(r, r.computed + n):
                self._free(r)
                self.out += r.remaining() - before
                break
            self.out += r.remaining() - before
            self.waiting.popleft()
            self.running.append(r)
            r.running = True
            batch.append((r, n))
            budget -= n
        if not batch:
            return None
        self.batch, self.started = batch, now
        prefill = n_pre = attended = pattn = 0
        for r, n in batch:
            attended += r.computed + n
            if r.computed < r.context:
                prefill, n_pre, pattn = prefill + n, n_pre + 1, pattn + n * r.context
        return self._factor(prefill) * step_time(self.cal["perf"], prefill, len(batch) - n_pre, attended, pattn)

    def _sample(self, q: list[float]) -> float:
        u = self.rng.random() * (len(q) - 1)
        i = min(int(u), len(q) - 2)
        return q[i] + (q[i + 1] - q[i]) * (u - i)

    def _factor(self, prefill: int) -> float:
        """Real step times scatter around the model's prediction (heavy steps by up to 50%): with a calibration's
        measured distributions (sim/platforms: STEP_NOISE, PREP_NOISE) each step draws its ratio, during Veer's
        preparation from that phase's; without, the mean slowdown."""
        if self.slow_q:
            return self._sample(self.slow_q)
        if not self.noise or (self.noise_prefill_only and not prefill):
            return self.slow
        return self.slow * self._sample(self.noise["prefill" if prefill else "decode"])

    def end_step(self, now: float) -> list[Request]:
        """The iteration ends: KV computed, one token per request whose prompt is done; the finished ones."""
        finished, emitted, self.ended = [], [], now
        for r, n in self.batch:  # `out` changes as remaining() would: by the tokens this step computed
            if not r.running:
                continue
            c, ctx = r.computed, r.context
            r.computed = c + n
            if c >= ctx:  # a decode step: one token
                self.out -= 1
            elif c + n < ctx:  # a prefill chunk, more to come
                self.out -= n
                continue
            else:  # the prompt's last chunk: its KV is complete, and the first token
                self._register(r, r.keys)
                self.out -= ctx - c + 1
            r.done += 1
            emitted.append(r)
            if r.done >= r.n_out:
                if r.out_ids is not None and self.cal.get("cache_outputs", True):  # see sim/platforms/dsv4_*.py
                    self._register(r, hashes(r.tokens + r.out_ids[:r.done], self.bs, r.salt))
                self.running.remove(r)
                r.running = False
                self._free(r)
                finished.append(r)
        self.batch = []
        if emitted:
            self.emit(emitted, now)
        return finished
