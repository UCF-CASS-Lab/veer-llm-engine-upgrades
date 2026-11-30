"""Load- and prefix-aware routing, as llm-d's default scheduling profile (README.md)."""

import itertools

# llm-d's default profile: prefix-cache-scorer 3, queue-scorer 2, kv-cache-utilization-scorer 2 (the fourth, no-hit-lru,
# only spreads requests that hit no cache anywhere, which the queue score and the round-robin tie-break already do).
# Each score is in [0, 1]; the instance with the highest weighted sum wins, ties in turn (llm-d's max-score-picker).
W_PREFIX, W_QUEUE, W_KV = 3.0, 2.0, 2.0
_turn = itertools.count()


def pick(instances: list, keys: list[int]):
    """The admitting instance with the highest score for a prompt with block hashes `keys`: the share of those blocks
    it holds; its waiting queue against the shortest and longest of the admitting instances; and its KV pool not held
    by requests (cached blocks free to evict count as free, as vLLM reports usage). None when no instance admits: the
    request waits at the router. (Plain loops: this runs for every request over every instance.) Ranking by the
    longest cached prefix alone sent a whole OpenSWE fleet to one instance: every session starts with the same two
    blocks."""
    cand = [x for x in instances if x.admitting]
    if not cand:
        return None
    qs = [len(x.waiting) for x in cand]
    lo, hi = min(qs), max(qs)
    total = len(keys)
    best, ties = -1.0, []
    for x, q in zip(cand, qs):
        ref, n = x.ref, 0
        for k in keys:
            if k not in ref:
                break
            n += 1
        s = (W_PREFIX * (n / total if total else 0.0) + W_QUEUE * (1.0 if hi == lo else (hi - q) / (hi - lo))
             + W_KV * (1.0 - (len(ref) - len(x.lru)) / x.n_blocks))
        if s > best:
            best, ties = s, [x]
        elif s == best:
            ties.append(x)
    return ties[next(_turn) % len(ties)]
