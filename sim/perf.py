"""Step-time model (README.md): iteration time = c0 + c_mixed · [any prefill] + c_prefill · prefill
tokens + c_decode · decode requests + c_attn · attended tokens + c_pattn · prefill tokens × their request's context
+ c_eager · [more tokens than the largest captured CUDA graph], fitted by non-negative least squares on per-step
engine logs. c_pattn is prefill attention over a long cached prefix (an agent call prefills ~100 tokens over 30K);
c_mixed is the fixed extra of a mixed batch over a decode-only one; c_eager is that of a batch too large for a CUDA
graph, which runs eagerly (Qwen3-30B-A3B-FP8 on a GH200: ~20 ms at 128 tokens, ~52 ms at 129). A calibration without
c_eager (fitted before it existed) has none. With `pad_decode`, a decode-only step costs what its batch padded to the
next captured CUDA graph size costs (vLLM's sizes 1, 2, 4, 8, 16, 24, ...): DeepSeek V4 Flash's decode steps take
~9.5 ms with 5 to 8 requests and ~11.6 ms with 9 to 15, a staircase a line misses by up to 12%.
A mixture-of-experts model (`experts`: [E, k], E experts, k per token) also pays c_expert per expected distinct expert
its step's tokens activate, E (1 - (1 - k/E)^T): the experts' weights are read once per step whatever the number of
tokens routed to them, so the cost rises steeply for the first requests and flattens (Qwen3-30B-A3B-FP8 on a GH200:
4.1 ms at 1 request, 6.3 ms at 4, 10.7 ms at 16), which a line in the requests missed by ~10%.
Calibrations fitted before either have neither `pad_decode` nor `experts` and are unchanged."""

import bisect
import functools
import gzip
import json
from pathlib import Path

import numpy as np
import yaml

KEYS = ("c0", "c_prefill", "c_decode", "c_attn", "c_pattn", "c_mixed", "c_eager", "c_expert")


@functools.cache
def graph_sizes(graph: int) -> list[int]:
    """vLLM's default CUDA graph capture sizes up to `graph` tokens."""
    return [s for s in [1, 2, 4] + list(range(8, graph + 1, 8)) if s <= graph]


def padded(graph: int, n: int) -> int:
    """`n` decode requests as the CUDA graph replays them: the next capture size (n itself above the largest)."""
    sizes = graph_sizes(graph)
    i = bisect.bisect_left(sizes, n)
    return sizes[i] if i < len(sizes) else n


def distinct(experts: list | None, tokens: float) -> float:
    """Expected distinct experts that `tokens` tokens activate (0 for a dense model)."""
    if not experts:
        return 0.0
    e, k = experts
    return e * (1.0 - (1.0 - k / e) ** tokens)


def step_time(c: dict, prefill: int, decode: int, attended: int, pattn: float) -> float:
    eager = c.get("graph_tokens") is not None and prefill + decode > c["graph_tokens"]
    if c.get("pad_decode") and not prefill:
        decode = padded(c["graph_tokens"], decode)
    return (c["c0"] + c["c_prefill"] * prefill + c["c_decode"] * decode + c["c_attn"] * attended
            + c["c_pattn"] * pattn + c["c_mixed"] * (prefill > 0) + c.get("c_eager", 0.0) * eager
            + c.get("c_expert", 0.0) * distinct(c.get("experts"), prefill + decode))


def graph_tokens(run: Path) -> int | None:
    """The largest batch (in tokens) the run's engine replays as a CUDA graph; None if not set in its config."""
    cc = yaml.safe_load((run / "config.yaml").read_text())["engine_args"].get("compilation_config") or {}
    return cc.get("max_cudagraph_capture_size")


def lag(t: np.ndarray, prefill: np.ndarray) -> int:
    """Which period belongs to step i: the one ending at it (0) or at step i - 1 (1). The step log's time is when the
    step's statistics reach the frontend; on one GPU (the GH200) they arrive a step late, so a prefill's cost shows in
    the period before its line. Chosen per run as the pairing whose periods grow with the prefill tokens."""
    per = np.diff(t)
    corr = [np.corrcoef(per[1 - k:len(per) - k], prefill[2:])[0, 1] for k in (0, 1)]
    return int(np.argmax(corr))


def release_event(run: Path) -> float | None:
    """The release event (absolute time), or None for a run without an upgrade."""
    if yaml.safe_load((run / "config.yaml").read_text())["mode"] == "steady":
        return None
    ph = [json.loads(l) for l in (run / "router_phases.jsonl").read_text().splitlines()]
    return next(p["t"] for p in ph if p["phase"] == "trigger")


def rows(run: Path, spans: list[tuple[float, float]] | None = None, index: bool = False):
    """(period s, prefill tokens, decode requests, attended tokens, prefill attention) per busy step of the run's
    first engine whose period lies within one of `spans` (absolute times; default: the whole run, or before the
    release event in an upgrade run). Under asynchronous scheduling a step's period is the time since the previous
    step; a step after an idle engine (nothing running or waiting) is left out. The step log has neither attended
    tokens nor which request prefills, so both come from the client records: attended tokens are the context
    lengths of the requests streaming at the step (prompt + tokens delivered so far); prefill attention is the
    step's prefill tokens × the prompt length of the oldest request sent before the step and still without its
    first token (first come, first served)."""
    steps = [json.loads(l) for l in sorted(run.glob("driver_1_*.steps.jsonl"))[0].read_text().splitlines()]
    steps = [s for s in steps if not s.get("dummy") and s.get("e", 0) == 0]
    t = np.array([s["t"] for s in steps])
    spans = spans or [(0.0, release_event(run) or np.inf)]
    k = lag(t, np.array([s["ctx_tok"] for s in steps]))
    keep = [i > k and any(lo <= t[i - k - 1] and t[i - k] < hi for lo, hi in spans) for i in range(len(t))]
    att = np.zeros(len(t))
    sent = []
    for r in map(json.loads, gzip.open(run / "loadgen.jsonl.gz", "rt")):
        if not r["events"]:
            continue
        ev = np.array(r["events"])
        sent.append((r["t_send"], ev[0, 0], r["prompt_len"]))
        i0, i1 = np.searchsorted(t, ev[0, 0]), np.searchsorted(t, ev[-1, 0])
        att[i0:i1] += r["prompt_len"] + np.cumsum(ev[:, 1])[np.searchsorted(ev[:, 0], t[i0:i1], "right") - 1]
    send, first, plen = np.array(sorted(sent)).T
    busy = [i for i in range(1, len(steps)) if keep[i] and steps[i - k - 1]["running"] + steps[i - k - 1]["waiting"] > 0]
    out = []
    for i in busy:
        n, pattn = steps[i]["ctx_tok"], 0.0
        if n:
            head = np.nonzero((send < t[i - 1]) & (first >= t[i] - 1e-4))[0]
            pattn = n * plen[head[0]] if len(head) else 0.0
        out.append((t[i - k] - t[i - k - 1], n, steps[i]["gen_reqs"], att[i], pattn))
    return (np.array(out), np.array(busy)) if index else np.array(out)


def nnls(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Least squares with every coefficient >= 0 (a step cannot get faster with more work): drop the most negative
    term and refit until none is negative."""
    keep = list(range(a.shape[1]))
    while True:
        c = np.linalg.lstsq(a[:, keep], b, rcond=None)[0]
        if (c >= 0).all():
            out = np.zeros(a.shape[1])
            out[keep] = c
            return out
        keep.pop(int(np.argmin(c)))


def pairs(run: Path) -> tuple[np.ndarray, np.ndarray]:
    """`rows` of `run` and, per row, the row it is paired with: consecutive busy steps (i, i + 1), each step in one pair.
    Under asynchronous scheduling a prefill step's statistics reach the frontend a step late and the next step's ~3 ms
    after them, so with lag 1 the decode step after a prefill gets a 3 ms period and the prefill both (vLLM 0.28 on a
    GH200, ShareGPT at >= 80% load: 20% of full-batch decode steps). A pair's summed period is right
    whichever of its two reports is late."""
    x, idx = rows(run, index=True)
    first = [j for j in range(len(idx) - 1) if idx[j + 1] == idx[j] + 1]
    keep, last = [], -2
    for j in first:
        if j > last + 1:  # disjoint pairs
            keep.append(j)
            last = j + 1
    keep = np.array(keep, dtype=int)
    return x, keep


def fit(runs: list[Path], held_out: list[Path] = (), experts: list | None = None, pads: tuple = (False, True),
        pair: bool = False) -> dict:
    """Coefficients from `runs` (`experts`: [E, k] of a mixture-of-experts model), with each decode padding of `pads`,
    whichever predicts `runs` better (chosen on the fitted runs, never on the held-out ones); the relative error per
    step (median, p90) on `held_out`, else on `runs`. With `pair`, fitted and scored on the summed time of pairs of
    consecutive steps (`pairs`)."""
    graph = graph_tokens(runs[0])
    x = np.vstack([rows(r) for r in runs])
    if pair:
        got = [pairs(r) for r in runs]
        x = np.vstack([xx for xx, _ in got])
        off = np.cumsum([0] + [len(xx) for xx, _ in got[:-1]])
        lead = np.concatenate([k + o for (_, k), o in zip(got, off)])  # first row of each pair, in x

    def one(pad: bool) -> tuple[dict, float]:
        dec = np.where(x[:, 1] == 0, [padded(graph, int(n)) for n in x[:, 2]], x[:, 2]) if pad else x[:, 2]
        a = np.column_stack([np.ones(len(x)), x[:, 1], dec, x[:, 3:], x[:, 1] > 0,
                             x[:, 1] + x[:, 2] > graph if graph is not None else np.zeros(len(x)),
                             [distinct(experts, t) for t in x[:, 1] + dec]])
        b = x[:, 0]
        if pair:  # each pair's features and periods summed
            a, b = a[lead] + a[lead + 1], b[lead] + b[lead + 1]
        coef = {**dict(zip(KEYS, map(float, nnls(a, b)))), "graph_tokens": graph, "pad_decode": pad,
                "experts": experts, **({"paired": True} if pair else {})}
        return coef, float(np.median(np.abs(a @ np.array([coef[k] for k in KEYS]) - b) / b))

    coef, fit_err = min((one(pad) for pad in (pads if graph is not None else (False,))), key=lambda c: c[1])
    if pair:
        err = []
        for r in (held_out or runs):
            yy, kk = pairs(r)
            pred = np.array([step_time(coef, *row[1:]) for row in yy])
            err.append(np.abs(pred[kk] + pred[kk + 1] - yy[kk, 0] - yy[kk + 1, 0]) / (yy[kk, 0] + yy[kk + 1, 0]))
        err = np.concatenate(err)
    else:
        y = np.vstack([rows(r) for r in held_out]) if held_out else x
        err = np.abs(np.array([step_time(coef, *row[1:]) for row in y]) - y[:, 0]) / y[:, 0]
    return {**coef, "steps": len(x), "fit_error_p50": fit_err, "error_on": "held-out runs" if held_out else "the fitted runs",
            "error_p50": float(np.median(err)), "error_p90": float(np.percentile(err, 90))}
