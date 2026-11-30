"""The three fixed workloads, built once from pinned sources.

    uv run --no-project --with pyarrow==21.0.0 --with tokenizers==0.22.1 --with huggingface_hub \
        python scripts/make_workloads.py            (scripts/download_assets.sh runs it)

Writes, per workload, the records a run replays (assets/workloads/<name>.jsonl; derived, not in git) and a manifest
of exactly which source rows were used and their token lengths (configs/workloads/<name>.json; in git). Rows are
picked by shuffling the source with SHUFFLE_SEED and keeping the first rows that pass the filters; a run's own
seed then only orders the fixed records and draws arrival times (bench/loadgen.py). Lengths are counted with
Qwen3's tokenizer (assets/Qwen3-4B); a model with another tokenizer gets the same texts, its own counts.
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
SHUFFLE_SEED = 0
SOURCES = {
    "sharegpt": {"repo": "anon8231489123/ShareGPT_Vicuna_unfiltered", "revision": "192ab2185289094fc556ec8ce5ce1e8e587154ca",
                 "files": ["ShareGPT_V3_unfiltered_cleaned_split.json"], "n": 3000,
                 "filters": "prompt 64-6000 tokens, output 4-2048 tokens; cut at a random assistant turn (same rng)"},
    "openr1": {"repo": "open-r1/OpenR1-Math-220k", "revision": "e4e141ec9dea9f8326f4d347be56105859b2bd68",
               "files": ["data/train-00000-of-00010.parquet"], "n": 1800,
               "filters": "default split, first shard; first R1 generation complete; output 16-20480 tokens"},
    "openswe": {"repo": "nvidia/Open-SWE-Traces", "revision": "1db674173119d71df45c22007af99e214600711a",
                "subset": "data/minisweagent/qwen36_27b/swe-rebench-v2", "n": 1000,
                "filters": "a session is cut before its first call whose prompt + output exceeds 32768 tokens; "
                           "at least 2 calls kept"},
}
MAX_CONTEXT = 32768
tok = Tokenizer.from_file(str(ROOT / "assets/Qwen3-4B/tokenizer.json"))
ntok = lambda text: len(tok.encode(text, add_special_tokens=False).ids)  # noqa: E731
render = lambda msgs: "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)  # noqa: E731
OPEN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"  # thinking off, as bench/loadgen.py's chatml


def text_of(m: dict) -> str:
    """A message's text: its content, then its tool calls as JSON (agent traces)."""
    calls = m.get("tool_calls")
    return (m.get("content") or "") + (("\n" + (calls if isinstance(calls, str) else json.dumps(calls))) if calls else "")


def sharegpt() -> list[dict]:
    convs = json.loads((ROOT / "assets/sharegpt").read_text())
    rng = random.Random(SHUFFLE_SEED)
    order = list(range(len(convs)))
    rng.shuffle(order)
    roles, out = {"human": "user", "gpt": "assistant"}, []
    for i in order:
        turns = [t for t in convs[i].get("conversations", []) if t.get("from") in roles]
        replies = [j for j, t in enumerate(turns) if t["from"] == "gpt" and j > 0]
        if not replies or any(turns[j]["from"] == turns[j + 1]["from"] for j in range(len(turns) - 1)):
            continue
        k = rng.choice(replies)
        msgs = [{"role": roles[t["from"]], "content": t["value"]} for t in turns[:k]]
        n_in, n_out = ntok(render(msgs) + OPEN), ntok(turns[k]["value"])
        if 64 <= n_in <= 6000 and 4 <= n_out <= 2048:
            out.append({"id": f"{convs[i]['id']}#{k}", "row": i, "messages": msgs, "output": turns[k]["value"],
                        "input_tokens": n_in, "output_tokens": n_out})
        if len(out) == SOURCES["sharegpt"]["n"]:
            return out
    raise AssertionError(f"only {len(out)} ShareGPT records pass the filters")


def openr1() -> list[dict]:
    s = SOURCES["openr1"]
    t = pq.read_table(hf_hub_download(s["repo"], s["files"][0], repo_type="dataset", revision=s["revision"])).to_pydict()
    order = list(range(len(t["problem"])))
    random.Random(SHUFFLE_SEED).shuffle(order)
    out = []
    for i in order:
        gens, done = t["generations"][i] or [], t["is_reasoning_complete"][i] or []
        if not gens or not done or not done[0]:
            continue
        msgs = [{"role": "user", "content": t["problem"][i]}]
        n_in, n_out = ntok(render(msgs) + OPEN), ntok(gens[0])
        if 16 <= n_out <= 20480:
            out.append({"id": t["uuid"][i], "row": i, "messages": msgs, "output": gens[0], "input_tokens": n_in, "output_tokens": n_out})
        if len(out) == s["n"]:
            return out
    raise AssertionError(f"only {len(out)} OpenR1 records pass the filters")


def openswe() -> list[dict]:
    """Sessions of mini-SWE-agent: each assistant message is one LLM call; the messages between two calls
    (tool output, user) are what the next call adds to the context."""
    s = SOURCES["openswe"]
    from huggingface_hub import HfApi

    files = sorted(f.rfilename for f in HfApi().dataset_info(s["repo"], revision=s["revision"]).siblings
                   if f.rfilename.startswith(s["subset"] + "/") and f.rfilename.endswith(".parquet"))
    out, used = [], []
    for f in files:  # in file order; rows of each file shuffled
        used.append(f)
        t = pq.read_table(hf_hub_download(s["repo"], f, repo_type="dataset", revision=s["revision"]),
                          columns=["trajectory_id", "messages"]).to_pydict()
        order = list(range(len(t["messages"])))
        random.Random(SHUFFLE_SEED).shuffle(order)
        for i in order:
            calls, pending, context = [], [], 0
            for m in t["messages"][i]:
                if m["role"] != "assistant":
                    pending.append({"role": m["role"], "content": text_of(m)})
                    continue
                new = render(pending) + OPEN if not calls else "<|im_end|>\n" + render(pending) + OPEN
                n_new, out_text = ntok(new), text_of(m)
                n_out = ntok(out_text)
                if context + n_new + n_out > MAX_CONTEXT:
                    break
                calls.append({"new": new, "output": out_text, "new_tokens": n_new, "output_tokens": n_out})
                context += n_new + n_out
                pending = []
            if len(calls) >= 2:
                out.append({"id": t["trajectory_id"][i], "row": f"{f}:{i}", "calls": calls,
                            "input_tokens": context - calls[-1]["output_tokens"], "output_tokens": sum(c["output_tokens"] for c in calls)})
            if len(out) == s["n"]:
                s["files"] = used
                return out
    raise AssertionError(f"only {len(out)} Open-SWE sessions pass the filters")


def stats(xs: list[int]) -> dict:
    return {q: int(np.percentile(xs, p)) for q, p in (("p10", 10), ("p50", 50), ("p90", 90), ("p99", 99), ("max", 100))} | {"mean": round(float(np.mean(xs)), 1)}


if __name__ == "__main__":
    for name in sys.argv[1:] or ("sharegpt", "openr1", "openswe"):
        recs = {"sharegpt": sharegpt, "openr1": openr1, "openswe": openswe}[name]()
        (ROOT / "assets/workloads").mkdir(parents=True, exist_ok=True)
        with open(ROOT / f"assets/workloads/{name}.jsonl", "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in recs)
        man = {**SOURCES[name], "shuffle_seed": SHUFFLE_SEED, "tokenizer": "Qwen3 (assets/Qwen3-4B/tokenizer.json)", "records": len(recs),
               "input_tokens": stats([r["input_tokens"] for r in recs]), "output_tokens": stats([r["output_tokens"] for r in recs]),
               "rows": [[r["id"], r["row"]] for r in recs]}
        if name == "openswe":
            man |= {"calls_per_session": stats([len(r["calls"]) for r in recs]),
                    "final_context_tokens": stats([r["input_tokens"] + r["calls"][-1]["output_tokens"] for r in recs])}
        (ROOT / "configs/workloads").mkdir(parents=True, exist_ok=True)
        (ROOT / f"configs/workloads/{name}.json").write_text(json.dumps(man, indent=1))
        print(name, len(recs), "records; input", man["input_tokens"], "output", man["output_tokens"])
