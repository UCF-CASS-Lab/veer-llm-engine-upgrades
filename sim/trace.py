"""Requests and arrivals exactly as the real runs make them (bench/loadgen.py): the same fixed records shuffled by
the run's seed, Poisson gaps from the same generator with the records replayed from the first once all are sent,
and closed-loop agents for sessions."""

import zlib

import numpy as np

from bench import loadgen


def records(w: dict, model: str, n: int, seed: int) -> list[dict]:
    reqs = loadgen.make_requests(w, model, n, seed)
    for i, r in enumerate(reqs):
        r.setdefault("request_id", f"r{i}")
    return reqs


def arrivals(n: int, rate: float, seed: int):
    """(seconds from t0, record index, pass) in time order, without end, as loadgen.run draws them."""
    rng, t, k = np.random.default_rng(seed), 0.0, 0
    while True:
        for i, gap in enumerate(rng.exponential(1.0 / rate, n)):
            t += gap
            yield t, i, k
        k += 1


def out_ids(rid: str, n: int) -> list[int]:
    """Stand-in ids for a call's output tokens (negative: never a real token), so that the session's next call,
    whose prompt starts with this output, finds its blocks in the prefix cache."""
    base = -(1 + zlib.crc32(rid.encode())) << 20
    return [base - j for j in range(n)]
