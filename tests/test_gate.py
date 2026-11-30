"""GPU-free: GPU turns on demand (upgrade.Gate) with fake ranks and a fake old release."""

import asyncio
import json
import subprocess
import time

from veer.router import Router
from veer.upgrade import Gate


class FakeOld:
    """The old release: records its utility calls; a sleeping process stands in for its process group."""

    def __init__(self, busy_steps: int = 0):
        self.calls, self.busy = [], busy_steps
        self.proc = subprocess.Popen(["sleep", "30"], start_new_session=True)

    async def call(self, kind, method, *args):
        self.calls.append(method)
        if method == "veer_yield" and self.busy:  # a batch still in flight for a few polls
            self.busy -= 1
            return False
        return True


def turns(tmp_path) -> list[dict]:
    return [p for p in map(json.loads, open(tmp_path / "router_phases.jsonl")) if p["phase"] == "turn"]


def test_turns_are_serialized_and_spaced(tmp_path):
    """Four ranks, three turns: one turn at a time, granted only when every rank asked, the old release yielded
    before and resumed after each turn, and at least w / r between turns."""
    async def rank(g, i, log):
        for what in ("a", "b", "c"):
            await g.want(what, i)
            log.append(("start", what, i))
            await asyncio.sleep(0.02 * (i + 1))  # ranks finish at different times
            log.append(("end", what, i))
            await g.done(i)

    async def run():
        r, old, log = Router({"log_dir": str(tmp_path)}), FakeOld(busy_steps=2), []
        g = Gate(r, old, 4, r_tpot=0.5, lease_s=5)
        await asyncio.gather(*(rank(g, i, log) for i in range(4)))
        old.proc.kill()
        return old, log

    old, log = asyncio.run(run())
    for what in "abc":  # every rank of a turn starts after every rank of the previous turn ended
        starts = [i for i, e in enumerate(log) if e[:2] == ("start", what)]
        assert len(starts) == 4
        prev = {"b": "a", "c": "b"}.get(what)
        if prev:
            assert max(i for i, e in enumerate(log) if e[:2] == ("end", prev)) < min(starts)
    assert old.calls.count("veer_unfreeze") == 3 and old.calls[:3] == ["veer_yield"] * 3
    t = turns(tmp_path)
    assert [x["what"] for x in t] == ["a", "b", "c"]
    for before, after in zip(t, t[1:]):  # the old release served at least w / r between turns
        assert after["gap_s"] >= before["w_s"] / 0.5 - 1e-3
        assert after["t"] - after["w_s"] - before["t"] >= after["gap_s"] - 0.01


def test_lease_kills_new_release(tmp_path):
    """A turn that is not done within its lease kills the new release and resumes the old one."""
    async def run():
        r, old = Router({"log_dir": str(tmp_path)}), FakeOld()
        new = subprocess.Popen(["sleep", "30"], start_new_session=True)
        r.newest = type("E", (), {"proc": new})()
        g = Gate(r, old, 1, lease_s=0.1)
        await g.want("hangs", 0)  # never done
        await asyncio.sleep(0.3)
        new.wait(timeout=5)
        old.proc.kill()
        return old, new

    old, new = asyncio.run(run())
    assert new.returncode == -9 and old.calls[-1] == "veer_unfreeze"
    phases = [json.loads(line) for line in open(tmp_path / "router_phases.jsonl")]
    assert any(p["phase"] == "fallback" and "lease" in p["reason"] for p in phases)


def test_expired_gate_closes_and_kills_only_its_release():
    import asyncio
    from types import SimpleNamespace as S
    from unittest.mock import patch
    from veer.upgrade import Gate

    async def run():
        old = S(serving=True)

        async def call(_, op):
            old.serving = op == "veer_unfreeze"
            return True
        old.call = call
        r = S(waiting=lambda: False, unstarted=lambda: 0, turn_admit=asyncio.Event(), token_gaps=[],
              tpot=lambda *a: None, phase=lambda *a, **k: None, newest=S(proc=S(pid=101)))
        g = Gate(r, old, 2, r_tpot=1e9)
        await asyncio.gather(g.want("p", 0), g.want("p", 1))
        await g.done(0, compiling=True)
        with patch("veer.upgrade.os.killpg") as kill:
            g._expire()
            await asyncio.sleep(0)
            r.newest.proc.pid = 202
            await g.done(1)
            await g.want("p", 0, resume=True)
            await asyncio.sleep(0)
            assert g.lease is None and old.serving
            assert [c.args[0] for c in kill.call_args_list] == [101]
    asyncio.run(run())


def test_router_turn_waits_for_a_rank_turn(tmp_path):
    """The router's own turn (the warm-up requests, F1) stops the old release like a rank turn, waits for a rank turn
    in progress, keeps the pacing gap after it, and is logged."""
    async def run():
        r, old, log = Router({"log_dir": str(tmp_path)}), FakeOld(), []
        g = Gate(r, old, 1, r_tpot=0.5, lease_s=5)

        async def rank():
            await g.want("graph", 0)
            log.append("rank start")
            await asyncio.sleep(0.05)
            log.append("rank end")
            await g.done(0)

        async def router():
            await asyncio.sleep(0.01)  # asks while the rank's turn runs
            async with g.router_turn("router_warmup"):
                log.append("router")

        await asyncio.gather(rank(), router())
        old.proc.kill()
        return old, log

    old, log = asyncio.run(run())
    assert log == ["rank start", "rank end", "router"]
    assert old.calls == ["veer_yield", "veer_unfreeze"] * 2
    t = turns(tmp_path)
    assert [x["what"] for x in t] == ["graph", "router_warmup"]
    assert t[1]["gap_s"] >= t[0]["w_s"] / 0.5 - 1e-3


def test_turn_waits_for_first_tokens_and_holds_arrivals(tmp_path):
    """A turn starts once the unstarted request has its first token; arrivals wait during the turn and enter after
    the old release's first token after it (its prefill must not follow the turn directly), or after 0.1 s."""
    from types import SimpleNamespace as S

    async def run():
        r, old = Router({"log_dir": str(tmp_path)}), FakeOld()
        g = Gate(r, old, 1, r_tpot=0.5, lease_s=5)
        r.reqs["a"] = S(out=[], t_arrive=time.time())
        asyncio.get_running_loop().call_later(0.05, lambda: r.reqs["a"].out.append(1))
        await g.want("graph", 0)
        assert r.reqs["a"].out and not r.turn_admit.is_set()
        await g.done(0)
        await asyncio.sleep(0.03)
        assert not r.turn_admit.is_set()  # no token since the turn
        r.token_gaps.append((time.time(), 0.014))
        await asyncio.sleep(0.01)
        assert r.turn_admit.is_set()
        await g.want("graph", 0)
        await g.done(0)
        await asyncio.sleep(0.15)  # no stream decoding: admitted after 0.1 s
        assert r.turn_admit.is_set()
        old.proc.kill()

    asyncio.run(run())
    t = turns(tmp_path)
    assert t[0]["prefill_wait_s"] >= 0.04 and t[0]["unstarted"] == 0


def test_serving_memory_sampling_does_not_block_the_event_loop(tmp_path):
    """A slow NVML read (0.3-0.7 s while the new release creates CUDA contexts) runs in a thread: the router keeps
    forwarding tokens meanwhile."""
    async def run():
        r = Router({"log_dir": str(tmp_path)})

        def slow_read():
            time.sleep(0.3)
            return time.time(), [1], [2]
        r._read_serving_memory = slow_read
        r.start_memory_sampling(engine=object())
        ticks, t0 = [], time.time()
        while time.time() - t0 < 0.5:
            await asyncio.sleep(0.01)
            ticks.append(time.time())
        r.memory_sampler.cancel()
        return ticks, r

    ticks, r = asyncio.run(run())
    assert max(b - a for a, b in zip(ticks, ticks[1:])) < 0.1
    assert len(r.serving_memory) >= 1 and (tmp_path / "serving_nvml.jsonl").exists()


def test_token_gaps_cost_does_not_grow_with_the_window(tmp_path):
    """The router's 2-minute token record is trimmed from the left: per-chunk cost stays flat as it fills (a list
    rebuilt on every chunk saturated the event loop above ~500 chunks/s), and tpot reads only the recent window."""
    r = Router({"log_dir": str(tmp_path)})
    for i in range(240_000):  # 2,000 chunks/s for 120 s
        r.token_gaps.append((i / 2000, 0.01))
    t = time.perf_counter()
    for i in range(240_000, 242_000):  # one more second, trimmed as the router does
        now = i / 2000
        r.token_gaps.append((now, 0.01))
        while r.token_gaps[0][0] < now - 120:
            r.token_gaps.popleft()
    assert time.perf_counter() - t < 0.1 and len(r.token_gaps) <= 240_001
    t = time.perf_counter()
    assert r.tpot(now - 5, now + 1) == 0.01 and time.perf_counter() - t < 0.05


def phases(tmp_path) -> list[dict]:
    return [json.loads(line) for line in open(tmp_path / "router_phases.jsonl")]



def test_adaptive_gate_co_runs_while_first_tokens_come_quickly(tmp_path):
    """Adaptive, no request waiting long for its first token: every turn is granted at once and the old release is
    never stopped (no veer_yield); the router's own turn takes no turn either."""
    from types import SimpleNamespace as S

    async def run():
        r, old = Router({"log_dir": str(tmp_path)}), FakeOld()
        r.reqs["fresh"] = S(out=[], t_arrive=time.time())  # waiting, but not for long
        g = Gate(r, old, 2, mode="adaptive")
        for what in ("profile_run", "graph 8 capture", "graph 4 capture"):
            await asyncio.wait_for(asyncio.gather(g.want(what, 0), g.want(what, 1)), 1)
            await g.done(0, compiling=True)  # a compiler yields and returns within a co-run turn
            await g.want(what, 0, resume=True)
            await asyncio.gather(g.done(0), g.done(1))
        async with g.router_turn("router_warmup"):
            pass
        await asyncio.sleep(0.6)
        g.close()
        old.proc.kill()
        return old, g

    old, g = asyncio.run(run())
    assert old.calls == [] and not g.engaged and not turns(tmp_path)
    assert [p["phase"] for p in phases(tmp_path)] == ["gate_adaptive"]


def test_adaptive_gate_engages_when_a_first_token_is_late(tmp_path):
    """Once a request has waited over wait_s for its first token, the next turns are paced; a turn already decided
    co-run stays so for the rank that asks for it late."""
    from types import SimpleNamespace as S

    async def run():
        r, old = Router({"log_dir": str(tmp_path)}), FakeOld()
        g = Gate(r, old, 2, r_tpot=1e9, mode="adaptive", wait_s=0.3)
        await g.want("a", 0)  # turn 0 decided co-run; rank 1 asks for it only after the engagement
        r.reqs["late"] = S(out=[], t_arrive=time.time())
        await asyncio.sleep(1.2)
        assert g.engaged
        r.reqs["late"].out.append(1)  # it got its token; the turn's pacing must not wait for it
        await g.want("a", 1)  # still co-run: every rank of a turn takes the same mode
        await asyncio.gather(g.done(0), g.done(1))
        await asyncio.wait_for(asyncio.gather(g.want("b", 0), g.want("b", 1)), 2)  # turn 1: paced
        await asyncio.gather(g.done(0), g.done(1))
        g.close()
        old.proc.kill()
        return old

    old = asyncio.run(run())
    assert old.calls == ["veer_yield", "veer_unfreeze"]
    assert [x["what"] for x in turns(tmp_path)] == ["b"]
    e = next(p for p in phases(tmp_path) if p["phase"] == "gate_engaged")
    assert e["reason"] == "a request waited for its first token" and e["waiting"] == 1 and e["wait_s"] == 0.3
    assert e["stalled"] == 0


def test_adaptive_gate_engages_when_a_decoding_stream_stalls(tmp_path):
    """Nothing new arrives: a request that is decoding and gets no token for over stall_s engages pacing; one that
    keeps getting tokens, or a finished one, does not."""
    from types import SimpleNamespace as S

    async def run():
        r, old = Router({"log_dir": str(tmp_path)}), FakeOld()
        now = time.time()
        r.reqs["flowing"] = S(out=[1, 2], done=False, max_tokens=10, t_last=now, t_arrive=now - 5)
        r.reqs["finished"] = S(out=[1] * 10, done=False, max_tokens=10, t_last=now - 9, t_arrive=now - 9)
        g = Gate(r, old, 1, mode="adaptive", stall_s=0.4)
        for _ in range(4):  # keeps streaming
            await asyncio.sleep(0.2)
            r.reqs["flowing"].t_last = time.time()
        assert not g.engaged
        await asyncio.sleep(1.0)  # its tokens stop
        assert g.engaged
        g.close()
        old.proc.kill()

    asyncio.run(run())
    e = next(p for p in phases(tmp_path) if p["phase"] == "gate_engaged")
    assert e["reason"] == "a decoding request waited for its next token" and e["stalled"] == 1 and e["waiting"] == 0


def test_adaptive_gate_engages_when_time_per_token_grows_past_slow_x(tmp_path):
    """Streams keep flowing (no backstop fires) but each token takes over slow_x times as long as before the
    trigger: pacing engages (RTX, NCCL all-reduce of two releases time-sharing the GPUs). A rise under slow_x, as
    co-running on GH200, does not."""

    async def run(after: float):
        r, old = Router({"log_dir": str(tmp_path)}), FakeOld()
        now = time.time()
        for i in range(280):  # before the trigger at 10 ms per token, ending 2 s before it
            r.token_gaps.append((now - 30 + i / 10, 0.01))
        g = Gate(r, old, 1, mode="adaptive", slow_x=8.0)
        for _ in range(10):
            r.token_gaps.append((time.time(), after))
            await asyncio.sleep(0.1)
        engaged = g.engaged
        g.close()
        old.proc.kill()
        return engaged

    assert not asyncio.run(run(0.05))  # 5x
    assert asyncio.run(run(0.12))  # 12x
    e = [p for p in phases(tmp_path) if p["phase"] == "gate_engaged"][-1]
    assert e["reason"].startswith("time per token") and abs(e["base_tpot_s"] - 0.01) < 1e-3 and e["tpot_s"] > 0.08
