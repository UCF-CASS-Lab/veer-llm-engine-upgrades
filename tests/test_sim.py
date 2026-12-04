"""Fleet simulator (sim/): the engine model, routing, each upgrade life cycle, and the run files bench.metrics reads.
CPU only; step times are a constant 10 ms unless a test says otherwise."""

import numpy as np
import pytest

from bench import metrics
from sim import router
from sim.cluster import Cluster
from sim.interconnect import Link
from sim.instance import Instance, Request, hashes
from sim.run import write

STEP = 0.01
CAL = {"block_size": 16, "blocks": 1000, "max_batched_tokens": 2048, "max_seqs": 256, "kv_bytes_per_token": 1e6,
       "perf": {"c0": STEP, "c_prefill": 0.0, "c_decode": 0.0, "c_attn": 0.0, "c_pattn": 0.0, "c_mixed": 0.0},
       "phases": [{"mode": "shadow", "load": None, "prep_s": 5.0, "slowdown": 2.0, "pause_s": 0.2, "retire_s": 1.0,
                   "turns": [[1.0, 0.5]]},
                  {"mode": "drain", "load": None, "startup_s": 3.0}, {"mode": "restart", "load": None, "startup_s": 3.0},
                  {"mode": "migrate", "load": None, "startup_s": 3.0}]}


def run_alone(x: Instance) -> float:
    now = 0.0
    while (d := x.step(now)) is not None:
        now += d
        x.end_step(now)
    return now


def test_one_request_one_token_per_step():
    times = []
    x = Instance(0, CAL, lambda rs, t: times.extend([t] * len(rs)))
    x.add(Request("a", list(range(100)), 5, {}), 0.0)
    run_alone(x)
    assert times == pytest.approx([STEP * i for i in range(1, 6)])


def test_chunked_prefill_takes_the_token_budget():
    times = []
    x = Instance(0, CAL, lambda rs, t: times.extend([t] * len(rs)))
    x.add(Request("a", list(range(5000)), 2, {}), 0.0)  # 2,048 + 2,048 + 904 prompt tokens, then decode
    run_alone(x)
    assert times == pytest.approx([3 * STEP, 4 * STEP])


def test_prefix_cache_and_session_output():
    x = Instance(0, CAL, lambda rs, t: None)
    prompt, out = list(range(64)), [-1 - i for i in range(32)]
    x.add(Request("a", prompt, 32, {}, out_ids=out), 0.0)
    run_alone(x)
    assert x.cached_prefix(hashes(prompt + out + [7] * 16, 16)) == 6  # prompt and output blocks, not the new one
    r = Request("b", prompt + out + list(range(100, 116)), 1, {})
    x.add(r, 0.0)
    x.step(0.0)
    assert r.computed == 96  # only the call's new tokens are computed


def test_drop_cache_keeps_running_kv_but_caches_nothing():
    x = Instance(0, CAL, lambda rs, t: None)
    done, live = list(range(64)), list(range(200, 264))
    x.add(Request("a", done, 1, {}), 0.0)
    run_alone(x)  # finished: its blocks stay in the prefix cache, held by no request
    b = Request("b", live, 3, {})
    x.add(b, 0.0)
    x.end_step(x.step(0.0))  # prefilled and still running
    x.drop_cache()
    assert x.cached_prefix(hashes(done, 16)) == 0 and x.cached_prefix(hashes(live, 16)) == 0
    assert b.computed == 64 and len(b.blocks) == 4  # continues on its own KV
    run_alone(x)
    assert b.done == 3 and x.ref == {}  # its blocks were private: freed, not cached


def test_asynchronous_scheduling_admits_a_step_later():
    x = Instance(0, CAL, lambda rs, t: None)
    x.add(Request("a", list(range(32)), 50, {}), 0.0)
    x.step(0.0)
    b = Request("b", list(range(100, 132)), 5, {})
    x.add(b, 0.5 * STEP)  # arrives during the first step: the second was already planned
    x.end_step(STEP)
    x.step(STEP)
    assert not b.running
    x.end_step(2 * STEP)
    x.step(2 * STEP)
    assert b.running
    idle = Instance(1, CAL, lambda rs, t: None)  # nothing running: nothing was planned ahead
    c = Request("c", list(range(32)), 5, {})
    idle.add(c, 1.0)
    idle.step(1.0)
    assert c.running


def test_full_pool_preempts_and_recomputes():
    emitted = {}
    x = Instance(0, {**CAL, "blocks": 10}, lambda rs, t: [emitted.__setitem__(r.rec["id"], emitted.get(r.rec["id"], 0) + 1) for r in rs])
    for rid in "ab":  # each needs 8 blocks at the end; 10 fit
        x.add(Request(rid, [ord(rid)] * 64, 60, {"id": rid}), 0.0)
    run_alone(x)
    assert emitted == {"a": 60, "b": 60}
    assert not x.running and not x.waiting


def test_router_prefers_the_cached_prefix_then_the_least_loaded():
    a, b = Instance(0, CAL, None), Instance(1, CAL, None)
    keys = hashes(list(range(64)), 16)
    b.ref[keys[0]] = 0
    assert router.pick([a, b], keys) is b
    b.ref.clear()
    b.add(Request("x", list(range(500)), 10, {}), 0.0)
    assert router.pick([a, b], keys) is a
    a.admitting = b.admitting = False
    assert router.pick([a, b], keys) is None


def cluster(mode: str, n: int = 1, k: int = 1, load: float | None = None, **cal) -> Cluster:
    reqs = [{"request_id": f"r{i}", "prompt_token_ids": [i] * 32, "max_tokens": 50} for i in range(400)]
    cfg = {"mode": mode, "instances": n, "k": k, "seed": 0, "link": {"gbit_s": 8.0, "latency_s": 0.001},
           "host_link": {"gbyte_s": 1.0, "gpus": 2},
           "workload": {"kind": "fixed", "load": load},
           "timing": {"trigger": 2.0, "prepare_at": 2.0, "after": 1.0, "after_upgrade": 1.0, "steady_after": 9.0, "cut": 5.0}}
    return Cluster(cfg, {**CAL, **cal}, reqs, 20.0, 0)


def phases_of(c: Cluster) -> dict:
    return {(p["phase"], p.get("instance")): p["t"] for p in c.phases}


def complete(records: list[dict]) -> bool:
    """Every finished request delivered exactly its tokens; none failed."""
    return all(sum(n for _, n in r["events"]) == 50 for r in records if r["status"] == "ok") and \
        {r["status"] for r in records} <= {"ok", "cut"}


def test_veer_life_cycle():
    c = cluster("shadow")
    recs = c.run()
    p = phases_of(c)
    assert (p["trigger", 0], p["hold", 0], p["released", 0], p["old_killed", 0]) == pytest.approx((2.0, 7.0, 7.2, 8.2))
    assert complete(recs)
    moved = [r for r in recs if r["t_send"] < 7.0 and r["events"][-1][0] > 7.2]
    gap = max(t2 - t1 for r in moved for (t1, _), (t2, _) in zip(r["events"], r["events"][1:]))
    assert 0.2 - 2 * STEP <= gap <= 0.2 + 2 * STEP  # the pause, which includes the end of the step in flight
    tokens = sorted(t for r in recs for t, _ in r["events"])
    assert not [t for t in tokens if 3.0 + 2 * STEP < t < 3.5]  # the GPU turn: the old release stops
    assert [t for t in tokens if 3.5 < t < 3.5 + 4 * STEP]  # and serves again after it


def test_costs_at_the_configured_load():
    shadow = {**CAL["phases"][0], "turns": [[1.0, 0.5]]}
    phases = [{**shadow, "load": 0.3}, {**shadow, "load": 0.8, "prep_s": 9.0, "turns": [[2.0, 0.5]]}, *CAL["phases"][1:]]
    for load, hold in ((0.8, 11.0), (0.55, 9.0)):  # 0.55: prep interpolated to 7 s, gaps of the 0.8 schedule stretched
        c = cluster("shadow", load=load, phases=phases)
        c.run()
        assert phases_of(c)["hold", 0] == pytest.approx(hold)


def test_drain_finishes_then_restarts():
    c = cluster("drain")
    recs = c.run()
    p = phases_of(c)
    assert p["hold", 0] == 2.0 and p["drained", 0] <= p["old_killed", 0]
    assert p["released", 0] == pytest.approx(p["old_killed", 0] + 3.0)
    assert not [r for r in recs if r["t_send"] < 2.0 and r["events"][-1][0] > p["old_killed", 0]]  # nothing moved
    assert complete(recs)


def test_restart_replays_with_the_delivered_tokens():
    c = cluster("restart")
    recs = c.run()
    p = phases_of(c)
    assert p["released", 0] == pytest.approx(5.0)
    assert [r for r in recs if r["t_send"] < 2.0 and r["events"][-1][0] > 5.0]  # interrupted, continued
    assert complete(recs)


def test_checkpoint_restores_kv_after_the_restart():
    """KV checkpointing: the running requests' KV goes out (bytes / (GPUs x bandwidth)), the start-up, the KV comes
    back; they continue without recompute, after exactly the restart's downtime plus the two copies."""
    c = cluster("ckpt")
    recs = c.run()
    p = phases_of(c)
    copy = next(q for q in c.phases if q["phase"] == "checkpoint")
    assert copy["tokens"] > 0 and copy["copy_s"] == pytest.approx(copy["tokens"] * 1e6 / 2 / 1e9)
    assert p["old_killed", 0] == pytest.approx(2.0 + copy["copy_s"])
    assert p["released", 0] == pytest.approx(2.0 + 3.0 + 2 * copy["copy_s"])
    assert c.recomputed == 0 and complete(recs)
    assert [r for r in recs if r["t_send"] < 2.0 and r["events"][-1][0] > p["released", 0]]  # interrupted, continued


def test_checkpoint_with_measured_costs():
    """KV checkpointing runs in the calibration: their copy-out-and-kill, start-up and copy-back times, not the
    assumed link and restart's start-up."""
    c = cluster("ckpt", phases=CAL["phases"] + [{"mode": "ckpt", "load": None, "save_s": 1.5, "startup_s": 4.0,
                                                 "restore_s": 0.2}])
    recs = c.run()
    p = phases_of(c)
    assert p["old_killed", 0] == pytest.approx(2.0 + 1.5)
    assert p["released", 0] == pytest.approx(2.0 + 1.5 + 4.0 + 0.2)
    assert c.recomputed == 0 and complete(recs)


def test_rollout_k_at_a_time_and_migration():
    c = cluster("migrate", n=4, k=2)
    recs = c.run()
    p = phases_of(c)
    assert p["trigger", 0] == p["trigger", 1] == 2.0
    assert p["trigger", 2] == p["trigger", 3] == pytest.approx(5.0)  # after the first group serves again
    assert complete(recs)


def test_simulated_run_reads_like_a_real_one(tmp_path):
    c = cluster("shadow")
    cfg = {**c.cfg, "name": "t"}
    write(tmp_path / "run", cfg, CAL, c, c.run(), 20.0, 0)
    w = metrics.windows(tmp_path / "run")
    assert w["u_start_s"] == 2.0 and w["update_s"] == pytest.approx(6.2)
    assert w["during_tok_s"] > 0 and w["held_s"] == pytest.approx(0.2)


def test_migration_waits_for_the_kv_flow():
    c = cluster("migrate", n=2, kv_bytes_per_token=1e7)  # 1e9 B/s: a 32-token context takes 0.32 s, recompute 10 ms
    ids, upgrade = set(), c._upgrade
    c._upgrade = lambda x: (ids.update(r.rid for r in x.running if x.i == 0), upgrade(x))[1]  # the first one's requests
    recs = c.run()
    moved = [r for r in recs if r["id"] in ids and r["status"] == "ok"]
    gaps = [max(t2 - t1 for (t1, _), (t2, _) in zip(r["events"], r["events"][1:])) for r in moved]
    assert moved and min(gaps) >= 0.32
    assert complete(recs)


def test_router_spreads_a_shared_short_prefix():
    """A few shared blocks do not outweigh a queue: the instance that served the first session does not take every
    later one (the cause of a 128-instance OpenSWE fleet routed to one instance)."""
    a, b = Instance(0, CAL, None), Instance(1, CAL, None)
    keys = hashes(list(range(128)), 16)  # 8 blocks, the first shared with an earlier session on a
    a.ref[keys[0]] = 0
    for i in range(3):
        a.add(Request(f"w{i}", list(range(1000 + i, 1100 + i)), 10, {}), 0.0)
    assert router.pick([a, b], keys) is b
    a.waiting.clear()
    assert router.pick([a, b], keys) is a  # same queue, a holds part of the prompt


def test_router_counts_stay_exact():
    """Each instance's outstanding tokens, kept up to date, equal a recount after every step (preemption in a small
    pool, a restart and its replays included)."""
    c = cluster("restart", n=2, blocks=12)
    step_end = c._step_end

    def checked(x):
        step_end(x)
        for y in c.inst:
            assert y.out == sum(r.remaining() for r in [*y.running, *y.waiting])
    c._step_end = checked
    assert complete(c.run())


def test_compact_records_match_full_ones():
    full, compact = cluster("shadow", n=2), cluster("shadow", n=2)
    compact.compact = True
    a, b = full.run(), compact.run()
    assert len(a) == len(b)
    for x, y in zip(a, b):
        ev = [t for t, _ in x["events"]]
        assert (y["first"], y["last"], y["n"]) == ((ev[0], ev[-1], len(ev)) if ev else (None, None, 0))
        assert y["gap"] == pytest.approx(max([t2 - t1 for t1, t2 in zip(ev, ev[1:])], default=0.0))
    assert sum(compact.tokens.values()) == sum(len(x["events"]) for x in a)
    assert sum(compact.tbt.values()) == sum(max(0, len(x["events"]) - 1) for x in a)


def test_compact_metrics_match_full_ones(tmp_path):
    runs = {}
    for name in ("full", "compact"):
        c = cluster("shadow", n=2)
        c.compact = name == "compact"
        cfg = {**c.cfg, "name": name, "records": name, "workload": {"kind": "fixed"}}
        write(tmp_path / name, cfg, CAL, c, c.run(), 20.0, 0)
        runs[name] = (metrics.windows if name == "full" else metrics.compact_windows)(tmp_path / name)
    a, b = runs["full"], runs["compact"]
    for k, v in a.items():
        if "tbt" in k and v:
            assert b[k] == pytest.approx(v, rel=0.03), k  # bucket width
        elif "tok_s" in k and v:
            assert b[k] == pytest.approx(v, rel=0.05), k  # 0.1-s bins at the edges of windows of a few seconds
        elif v is not None:
            assert b[k] == pytest.approx(v), k


def test_llumnix_migrates_live():
    """Running requests continue on the other instance after one short stop (the last block's copy), not the
    start-up; the upgraded instance restarts once empty."""
    c = cluster("llumnix", n=2)
    ids, upgrade = set(), c._upgrade
    c._upgrade = lambda x: (ids.update(r.rid for r in x.running if x.i == 0), upgrade(x))[1]
    recs = c.run()
    p = phases_of(c)
    assert p["drained", 0] <= p["old_killed", 0] and p["released", 0] == pytest.approx(p["old_killed", 0] + 3.0)
    moved = [r for r in recs if r["id"] in ids and r["status"] == "ok"]
    gaps = [max(t2 - t1 for (t1, _), (t2, _) in zip(r["events"], r["events"][1:])) for r in moved]
    assert moved and max(gaps) < 0.5  # a 16-token block at 1e9 B/s, a link latency and a step; the start-up is 3 s
    assert complete(recs)


def test_llumnix_fast_link_moves_no_token_twice():
    """With a fast link the last block lands before the source's step in flight ends; that step must not process the
    moved request again (no duplicate token, no removal of a request the source no longer holds)."""
    c = cluster("llumnix", n=2)
    c.links = [Link(gbit_s=100.0, latency_s=1e-6) for _ in c.inst]  # copies finish milliseconds apart, within a step
    landed, land = [], c._land

    def checked(r, y, ctx):
        assert all(r is not q for z in c.inst for q, _ in z.batch), "a step in flight still holds the moved request"
        landed.append(r)
        land(r, y, ctx)
    c._land = checked
    assert complete(c.run()) and landed


def test_agents_run_past_the_last_session_salted():
    """Closed loop: once every session has been used, agents start again from the first one (pass k), its blocks
    salted with k so that no copy hits the cached blocks of an earlier pass."""
    sessions = [{"request_id": f"s{i}", "calls": [([i] * 32, 5), ([i + 100] * 16, 5)]} for i in range(3)]
    cfg = {"mode": "steady", "instances": 1, "k": 1, "seed": 0, "workload": {"kind": "fixed", "closed": True},
           "timing": {"trigger": 2.0, "prepare_at": 2.0, "after": 1.0, "after_upgrade": 1.0, "steady_after": 4.0, "cut": 5.0}}
    recs = Cluster(cfg, CAL, sessions, 0.0, 2).run()
    ids = {r["session"] for r in recs}
    assert {"s0", "s0.p1"} <= ids  # the first session again, as a copy
    first, copy = (next(r for r in recs if r["session"] == s and r["call"] == 0) for s in ("s0", "s0.p1"))
    assert first["prompt_len"] == copy["prompt_len"] and first["id"] != copy["id"]
    assert complete(recs) or {r["status"] for r in recs} <= {"ok", "cut"}


def test_step_log_pairing_follows_the_prefill_cost():
    from sim.perf import lag
    pf = np.array([0, 0, 900, 0, 0, 900, 0, 0, 0, 900, 0, 0] * 20)
    cost = np.where(pf > 0, 0.05, 0.01)
    on_time = np.concatenate([[0.0], np.cumsum(cost[1:])])  # the period ending at a step is its own
    late = np.concatenate([[0.0], np.cumsum(cost[2:]), [on_time[-1] + 0.01]])  # its line arrives a step late
    assert lag(on_time, pf) == 0 and lag(late, pf) == 1


def test_nonnegative_fit_and_eager_steps():
    from sim.perf import nnls, step_time
    a = np.column_stack([np.ones(4), [0, 1, 2, 3]])
    assert (nnls(a, np.array([3.0, 2.0, 1.0, 0.0])) >= 0).all()
    c = {"c0": 0.01, "c_prefill": 0.0, "c_decode": 0.0, "c_attn": 0.0, "c_pattn": 0.0, "c_mixed": 0.0,
         "c_eager": 0.04, "graph_tokens": 128}
    assert step_time(c, 100, 28, 0, 0) == pytest.approx(0.01) and step_time(c, 100, 29, 0, 0) == pytest.approx(0.05)
    assert step_time({k: v for k, v in c.items() if k not in ("c_eager", "graph_tokens")}, 2000, 0, 0, 0) == 0.01


def test_continuing_from_the_release_event_matches_a_whole_run():
    """sim.run.group: a run simulated as another method's up to the release event, then continued as its own, is
    the same run (router tie-breaks restart from the same turn in both)."""
    import itertools
    for mode, k in (("shadow", 1), ("drain", 2), ("llumnix", 2), ("restart", 4)):
        router._turn = itertools.count()
        whole = cluster(mode, n=4, k=k)
        a = whole.run()
        router._turn = itertools.count()
        shared = cluster("steady", n=4)
        shared.run_to_release()
        shared.adopt(whole.cfg)
        b = shared.run()
        assert a == b and whole.phases == shared.phases, mode


def test_decode_steps_pay_for_the_padded_cuda_graph():
    """pad_decode: 5 to 8 decode requests cost the same (the graph of 8); prefill steps and old calibrations are
    unchanged."""
    from sim.perf import padded, step_time
    c = {"c0": 0.0, "c_prefill": 0.0, "c_decode": 1.0, "c_attn": 0.0, "c_pattn": 0.0, "c_mixed": 0.0, "graph_tokens": 128}
    assert [padded(128, n) for n in (1, 3, 5, 8, 9, 17, 128, 200)] == [1, 4, 8, 8, 16, 24, 128, 200]
    assert step_time({**c, "pad_decode": True}, 0, 5, 0, 0) == step_time({**c, "pad_decode": True}, 0, 8, 0, 0) == 8.0
    assert step_time(c, 0, 5, 0, 0) == 5.0 and step_time({**c, "pad_decode": True}, 10, 5, 0, 0) == 5.0


def test_score_completed_fleet_reports_largest_passing_wave(tmp_path, monkeypatch, capsys):
    import json
    from sim import run

    monkeypatch.setattr(run, "ROOT", tmp_path)
    cfgs = []
    for mode, k, attainment in [("steady", 0, 1.0), ("shadow", 8, 0.99),
                                 ("drain", 8, 0.96), ("drain", 4, 0.98), ("restart", 4, 0.95)]:
        cfg = dict(mode=mode, k=k, name=f"fleet-{mode}-{k}", seed=0, slo_bound={})
        cfgs.append(cfg)
        folder = tmp_path / "results" / f"date_sim-{cfg['name']}_0"
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(dict(u_start_s=10, update_s=5, attainment=attainment)))

    def score(path, ref, span, bound):
        assert span == (10, 15)
        return {"slo_rel": json.loads((path / "summary.json").read_text())["attainment"]}

    monkeypatch.setattr(run.metrics, "compact_slo", score)
    assert run.search(cfgs, jobs=1) == 0
    text = capsys.readouterr().out
    for mode, wave in [("shadow", 8), ("drain", 4), ("restart", "none")]:
        assert f"{mode}: largest passing wave = {wave}" in text
