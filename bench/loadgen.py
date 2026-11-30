"""Load generator: pre-tokenized prompts, Poisson arrivals, per-token timestamps (tools env).

Workloads (config `workload`); every request runs with `ignore_eos` and `max_tokens` = its reference
answer's token count, so every mode generates exactly the same tokens per request:
- `sharegpt`: first human turn as prompt;
- `sharegpt-mt`: a conversation up to a random assistant turn, through the model's chat template, so
  multi-turn contexts reach `max_input` (ShareGPT v3, 64-6k tokens);
- `longbench`: LongBench v1 English tasks, context + question through the chat template (8k-24k tokens);
- `synthetic`: random token ids; `input_len` and `output_len` fixed or uniform in [lo, hi] (the long-output
  mix);
- `prefix-heavy`: one of `prefixes` shared random prefixes of `prefix_len` tokens, then a random suffix
  (a standing-cost trace);
- `mix`: the production-like trace: `parts` (sharegpt-mt, optionally with Qwen3 thinking on (`think`) as the
  reasoning part, longbench) in proportion to their `share`, each
  conversation behind one of `system_prompts` shared system prompts (so the prefix cache hits), a `sampled`
  fraction at Qwen3's default sampling (T 0.6, top-p 0.95, top-k 20) with natural (EOS) lengths.
- `fixed`: one of the pinned workloads (`name`: sharegpt, openr1, openswe), built by
  scripts/make_workloads.py into assets/workloads/<name>.jsonl. The run's seed shuffles the fixed records (it does
  not pick other rows). A record is one request (chat messages, output length = the reference answer's tokens), or
  for openswe a session: a list of calls, each adding the recorded new messages to the previous call's prompt and
  the model's own output, its output length the recorded one. Sessions are replayed by `agents` closed-loop agents.
Each request's record: id, t_send, prompt_len, max_tokens, events [[t, n_tokens], ...], status.
"""

import asyncio
import json
import random
import time
from pathlib import Path

import aiohttp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def chatml(msgs: list[dict], think: bool = False) -> str:
    """Qwen3's chat format (ChatML), written out so no template engine is needed; all models in this study are
    Qwen3. Thinking off closes an empty think block, as Qwen3's template does with enable_thinking=False."""
    body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
    return body + "<|im_start|>assistant\n" + ("" if think else "<think>\n\n</think>\n\n")


def system_prompts(k: int) -> list[str]:
    """`k` shared system prompts: the first k ShareGPT replies of 2,000-4,000 characters (file order, so
    every seed and method shares them)."""
    convs = json.loads((ROOT / "assets/sharegpt").read_text())
    texts = (t["value"] for c in convs for t in c.get("conversations", []) if t.get("from") == "gpt")
    return [next(t for t in texts if 2000 <= len(t) <= 4000) for _ in range(k)]


def make_requests(w: dict, model: str, n: int, seed: int) -> list[dict]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ROOT / model)
    rng = random.Random(seed)
    reqs = []
    system = lambda: [{"role": "system", "content": rng.choice(w["system"])}] if w.get("system") else []
    if w["kind"] == "mix":
        systems = system_prompts(w["system_prompts"])
        total = sum(part["share"] for part in w["parts"])
        for i, part in enumerate(w["parts"]):
            k = n - len(reqs) if i == len(w["parts"]) - 1 else round(n * part["share"] / total)
            reqs += make_requests({**part, "system": systems}, model, k, seed * 7 + i)
        rng.shuffle(reqs)
        for r in reqs:
            if rng.random() < w["sampled"]:
                r.update(temperature=0.6, top_p=0.95, top_k=20)
    elif w["kind"] == "prefix-heavy":
        draw = lambda v: rng.randint(*v) if isinstance(v, list) else v
        prefixes = [[random.Random(j).randrange(1000, tok.vocab_size - 1000) for _ in range(w["prefix_len"])]
                    for j in range(w["prefixes"])]
        for i in range(n):
            ids = rng.choice(prefixes) + [rng.randrange(1000, tok.vocab_size - 1000) for _ in range(draw(w["input_len"]))]
            reqs.append({"prompt_token_ids": ids, "max_tokens": draw(w["output_len"])})
    elif w["kind"] == "synthetic":
        draw = lambda v: rng.randint(*v) if isinstance(v, list) else v  # fixed length or uniform [lo, hi]
        for i in range(n):
            ids = [rng.randrange(1000, tok.vocab_size - 1000) for _ in range(draw(w["input_len"]))]
            reqs.append({"prompt_token_ids": ids, "max_tokens": draw(w["output_len"])})
    elif w["kind"] == "fixed":
        recs = [json.loads(line) for line in (ROOT / f"assets/workloads/{w['name']}.jsonl").read_text().splitlines()]
        rng.shuffle(recs)
        for r in recs[:n]:
            if "calls" in r:  # a session: (new tokens, output length) per call
                calls = [(tok(c["new"], add_special_tokens=False)["input_ids"],
                          max(2, len(tok(c["output"], add_special_tokens=False)["input_ids"]))) for c in r["calls"]]
                reqs.append({"calls": calls, "max_tokens": sum(o for _, o in calls), "source": r["id"]})
            else:  # at least two output tokens: a one-token output has no time between tokens
                reqs.append({"prompt_token_ids": tok(chatml(r["messages"]))["input_ids"], "source": r["id"],
                             "max_tokens": max(2, len(tok(r["output"], add_special_tokens=False)["input_ids"]))})
        assert len(reqs) == n, f"workload {w['name']} has {len(reqs)} records, {n} asked"
    elif w["kind"] == "sharegpt-mt":
        convs = json.loads((ROOT / "assets/sharegpt").read_text())
        rng.shuffle(convs)
        roles = {"human": "user", "gpt": "assistant"}
        for c in convs:
            turns = [t for t in c.get("conversations", []) if t.get("from") in roles]
            replies = [i for i, t in enumerate(turns) if t["from"] == "gpt" and i > 0]
            if not replies or any(turns[i]["from"] == turns[i + 1]["from"] for i in range(len(turns) - 1)):
                continue
            k = rng.choice(replies)
            msgs = system() + [{"role": roles[t["from"]], "content": t["value"]} for t in turns[:k]]
            prompt = tok(chatml(msgs, w.get("think", False)))["input_ids"]
            # thinking on: the reasoning length is the model's, up to max_output (natural EOS in the mix)
            out_len = w["max_output"] if w.get("think") else len(tok(turns[k]["value"])["input_ids"])
            if (w["min_input"] <= len(prompt) <= w["max_input"]
                    and w.get("min_output", 4) <= out_len <= w["max_output"]):
                reqs.append({"prompt_token_ids": list(prompt), "max_tokens": out_len})
            if len(reqs) == n:
                break
    elif w["kind"] == "longbench":
        rows = [json.loads(l) for f in sorted((ROOT / "assets/longbench").rglob("*.jsonl"))
                for l in f.read_text().split("\n") if l]  # not splitlines(): texts contain U+2028
        rows = [r for r in rows if r.get("language") == "en"]
        rng.shuffle(rows)
        for r in rows:
            msgs = system() + [{"role": "user", "content": f"{r['context']}\n\nQuestion: {r['input']}\nAnswer:"}]
            prompt = tok(chatml(msgs))["input_ids"]
            answer = len(tok(r["answers"][0] if r["answers"] else "")["input_ids"])
            out_len = min(max(answer, w.get("min_output", 16)), w["max_output"])
            if w["min_input"] <= len(prompt) <= w["max_input"]:
                reqs.append({"prompt_token_ids": list(prompt), "max_tokens": out_len})
            if len(reqs) == n:
                break
    else:
        convs = json.loads((ROOT / "assets/sharegpt").read_text())
        rng.shuffle(convs)
        for c in convs:
            turns = c.get("conversations", [])
            if len(turns) < 2 or turns[0]["from"] != "human" or turns[1]["from"] != "gpt":
                continue
            prompt = tok(turns[0]["value"])["input_ids"]
            out_len = len(tok(turns[1]["value"])["input_ids"])
            if 4 <= len(prompt) <= w["max_input"] and w.get("min_output", 4) <= out_len <= w["max_output"]:
                reqs.append({"prompt_token_ids": prompt, "max_tokens": out_len})
            if len(reqs) == n:
                break
    assert len(reqs) == n, f"only {len(reqs)} of {n} requests fit the workload limits"
    mix = w["kind"] == "mix"  # natural lengths; the parts set their own sampling
    for i, r in enumerate(reqs):
        r.update(request_id=f"r{i}", seed=seed * 100_000 + i, ignore_eos=not mix)
        if not mix:
            r["temperature"] = w.get("temperature", 0.0)
    return reqs


async def send(session: aiohttp.ClientSession, url: str, req: dict, rec: dict) -> list[int]:
    """One request; returns the output token ids."""
    tokens: list[int] = []
    rec.update(id=req["request_id"], t_send=time.time(), prompt_len=len(req["prompt_token_ids"]),
               max_tokens=req["max_tokens"], events=[], status="running")
    try:
        async with session.post(url + "/generate", json=req) as r:
            assert r.status == 200, f"HTTP {r.status}: {await r.text()}"
            async for line in r.content:
                msg = json.loads(line)
                if msg.get("t"):
                    rec["events"].append([time.time(), len(msg["t"])])
                    tokens += msg["t"]
                if msg.get("done"):
                    rec["status"] = "ok"
        n = sum(e[1] for e in rec["events"])
        if rec["status"] != "ok" or n > req["max_tokens"] or (req["ignore_eos"] and n != req["max_tokens"]):
            rec["status"] = f"error: {n} of {req['max_tokens']} tokens, stream {rec['status']}"
    except Exception as e:  # recorded per request; the run reports every failure
        rec["status"] = f"error: {type(e).__name__}: {e}"
    return tokens


async def play(session: aiohttp.ClientSession, url: str, req: dict, records: list[dict], until: list[float] | None = None) -> None:
    """Send a request, or replay a session call by call; one record per call (`session`, `call`). A call's prompt
    is the previous call's prompt and the model's own output, then the call's recorded new messages, so the
    engine's prefix cache sees what an agent's context is. A session stops at a failed call and makes no new
    call after `until`."""
    if "calls" not in req:
        rec: dict = {}
        records.append(rec)
        await send(session, url, req, rec)
        return
    context: list[int] = []
    for k, (new, n_out) in enumerate(req["calls"]):
        if until and time.time() >= until[0]:
            return
        rec = {"session": req["request_id"], "call": k}
        records.append(rec)
        prompt = context + new
        out = await send(session, url, {"request_id": f"{req['request_id']}.{k}", "prompt_token_ids": prompt, "max_tokens": n_out,
                                        "seed": req["seed"], "ignore_eos": True, "temperature": 0.0}, rec)
        if rec["status"] != "ok":
            return
        context = prompt + out


async def run(url: str, reqs: list[dict], rate: float, seed: int, t0: float, until: list[float],
              grace: float = 900, agents: int = 0, cut: float | None = None) -> list[dict]:
    """Open loop: request i is sent at t0 + its Poisson arrival time, until `until[0]` (absolute; the caller
    may move it while running, e.g. to the actual trigger + `after`). After the last record the records are
    replayed from the first, in the same order (request ids `<id>.p<k>` for pass k + 1; logged), so a fast
    engine never runs out. Requests still unfinished `grace` seconds after `until[0]` are cancelled and recorded
    as failed, never awaited forever. With `cut`, shorter runs instead: after `until[0]` the run waits only until
    every request sent has its first token (at most `cut` s), then cancels the rest and records them as `cut`
    (their tokens count; not failures). With `agents`, closed loop instead: that many agents each replay one
    session after another (agent k starts k seconds after t0) until `until[0]`."""
    rng = np.random.default_rng(seed)
    records, tasks = [], []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=None),
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        queue = iter(reqs)

        async def agent(k: int) -> None:
            await asyncio.sleep(max(0.0, t0 + k - time.time()))
            while time.time() < until[0]:
                req = next(queue, None)
                assert req is not None, "ran out of sessions; raise the request count"
                await play(session, url, req, records, until)

        if agents:
            tasks = [asyncio.create_task(agent(k)) for k in range(agents)]
            while time.time() < until[0] and not any(x.done() for x in tasks):  # `until` may move
                await asyncio.sleep(0.5)
            for x in tasks:  # an agent that stopped early (out of sessions) would shorten the run silently
                if x.done() and x.exception():
                    raise x.exception()
        t, k = t0, 0  # k: pass over the records (the first pass draws the same arrivals as without replay)
        while not agents and t < until[0]:
            for req, gap in zip(reqs, rng.exponential(1.0 / rate, len(reqs))):
                t += gap
                if t >= until[0]:
                    break
                await asyncio.sleep(max(0.0, t - time.time()))
                tasks.append(asyncio.create_task(play(session, url, req if k == 0 else {**req, "request_id": f"{req['request_id']}.p{k}"},
                                                      records, until)))
            else:
                k += 1
                print(f"all {len(reqs)} records sent at {time.time() - t0:.0f} s; replaying them from the first (pass {k + 1})", flush=True)
        if cut is None:
            _, pending = await asyncio.wait(tasks, timeout=max(1.0, until[0] + grace - time.time()))
        else:
            while time.time() < until[0]:  # `until` can move (and is infinite while the upgrade runs)
                await asyncio.sleep(0.5)
            while time.time() < until[0] + cut and any(r.get("status") == "running" and not r["events"] for r in records):
                await asyncio.sleep(0.5)
            pending = {x for x in tasks if not x.done()}
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    for rec in records:
        if rec.get("status") == "running":
            rec["status"] = "cut" if cut is not None else f"error: unfinished {grace:.0f} s after the last arrival"
    return records


async def saturate(url: str, reqs: list[dict]) -> float:
    """Send all requests at once; output tokens per second until half of them have finished, i.e.
    while the engine is still saturated (calibration)."""
    records = [{} for _ in reqs]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        await asyncio.gather(*(send(session, url, q, r) for q, r in zip(reqs, records)))
    bad = [r["status"] for r in records if r["status"] != "ok"]
    assert not bad, f"calibration requests failed: {bad[:3]}"
    half_done = float(np.median([r["events"][-1][0] for r in records]))
    start = min(r["t_send"] for r in records)
    n = sum(n for r in records for t, n in r["events"] if t <= half_done)
    return n / (half_done - start)


async def closed(url: str, reqs: list[dict], streams: int, duration: float) -> dict:
    """Closed loop: keep `streams` requests in flight for `duration` s (standing cost). Output
    tokens/s inside the window, and the median TPOT of requests that started and finished inside it."""
    records, it = [], iter(reqs)
    t0 = time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        async def stream() -> None:
            while time.time() < t0 + duration:
                records.append({})
                await send(session, url, next(it), records[-1])
        await asyncio.gather(*(stream() for _ in range(streams)))
    bad = [r["status"] for r in records if r["status"] != "ok"]
    assert not bad, f"closed-loop requests failed: {bad[:3]}"
    n = sum(k for r in records for t, k in r["events"] if t <= t0 + duration)
    tpot = [(r["events"][-1][0] - r["events"][0][0]) / (sum(k for _, k in r["events"]) - 1)
            for r in records if r["events"][-1][0] <= t0 + duration and sum(k for _, k in r["events"]) > 1]
    return {"streams": streams, "tok_s": n / duration, "tpot_p50": float(np.median(tpot)), "requests": len(records)}
