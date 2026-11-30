"""Driver: one vLLM instance (public `AsyncLLM` API) behind a small HTTP API. Runs in a release env.

    .venvs/vllm-<ver>/bin/python -m veer.driver --port 8101 --engine-args '{"model": ...}'

Endpoints (JSON; streams are newline-delimited JSON):
- GET  /health                  -> {"version"}; the server only listens once the engine is ready.
- POST /generate                {request_id, prompt_token_ids, max_tokens, temperature, seed, ignore_eos, top_p, top_k}
                                -> stream of {"t": [new token ids], "cached": n (first line), "done": bool}
- POST /utility/<method>        {"args": [...]} -> engine-core utility call (methods added by the adapter)
- POST /rpc/<method>            {"args": [...]} -> `collective_rpc` on every worker

Prints `VEER_PHASE {"phase", "t"}` lines on stdout; the router logs and bench/metrics.py parses them.
"""

import argparse
import asyncio
import json
import os
import time

from aiohttp import web


def phase(name: str, **extra) -> None:
    print("VEER_PHASE " + json.dumps({"phase": name, "t": time.time(), **extra}), flush=True)


def engine_options(args: dict, version: str) -> dict:
    """Expose linear_backend as a bench option on both source and target engines."""
    args = dict(args)
    if "linear_backend" in args:
        backend = args.pop("linear_backend")
        config = dict(args.get("kernel_config") or {})
        if "linear_backend" in config and config["linear_backend"] != backend:
            raise ValueError("conflicting linear_backend settings")
        args["kernel_config"] = {**config, "linear_backend": backend}
    return args


class OutputJournal:
    """Retain outputs independently of network delivery until the router acknowledges."""
    def __init__(self):
        self.records = {}

    def start(self, body):
        self.records[body["request_id"]] = dict(id=body["request_id"], prompt=body["prompt_token_ids"],
            output=[], done=False, computed=0, blocks=[], more=[])

    def append(self, rid, tokens, done):
        rec = self.records[rid]
        rec["output"].extend(tokens)
        rec["done"] = done

    def ack(self, ids):
        for rid in ids:
            self.records.pop(rid, None)

    def boundary(self, unfinished):
        live = {r["id"] for r in unfinished}
        if any(rid not in live and not r["done"] for rid,r in self.records.items()):
            return None
        return unfinished + [{**r, "output": list(r["output"])} for rid,r in self.records.items()
                             if rid not in live and r["done"]]


def step_logger(path: str):
    """A vLLM stat logger that writes one JSON line per engine step, the data the fleet simulator's step-time
    model is fitted on. Under asynchronous scheduling `ms` is only the time the engine core
    blocked on the step's result; `t`, when the step's stats reach this process, gives the step period."""
    from vllm.v1.metrics.loggers import StatLoggerBase

    out = open(path, "a", buffering=1)  # line-buffered: the router kills the driver, so nothing may wait in a buffer

    class StepLog(StatLoggerBase):
        def __init__(self, vllm_config, engine_index: int = 0):
            pass

        def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx: int = 0):
            d = getattr(scheduler_stats, "iteration_details", None)
            if d is None:
                return
            pc = scheduler_stats.prefix_cache_stats
            out.write(json.dumps({
                "t": time.time(), "e": engine_idx, "i": d.iteration_index, "ms": round(d.elapsed_ms, 3),
                "dummy": d.is_dummy, "ctx_reqs": d.num_ctx_requests, "ctx_tok": d.num_ctx_tokens,
                "gen_reqs": d.num_generation_requests, "gen_tok": d.num_generation_tokens,
                "running": scheduler_stats.num_running_reqs, "waiting": scheduler_stats.num_waiting_reqs,
                "kv": round(scheduler_stats.kv_cache_usage, 5), "pc_queries": pc.queries, "pc_hits": pc.hits,
                "preempted": iteration_stats.num_preempted_reqs if iteration_stats else 0,
            }) + "\n")

        def log_engine_initialized(self):
            pass

    return StepLog


async def serve(port: int, engine_args: dict, step_log: str | None = None) -> None:
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    loggers = None
    if step_log and vllm.__version__.startswith("0.25."):
        phase("step_log_disabled", reason="vLLM 0.25 exposes perf_stats, not iteration_details")
        step_log = None
    if step_log:
        # Iteration details exist only with this flag; disable_log_stats drops vLLM's default logger, which
        # would otherwise print every step at INFO. A custom logger keeps the engine's stats on.
        engine_args = {**engine_args, "enable_logging_iteration_details": True, "disable_log_stats": True}
        loggers = [step_logger(step_log)]
    engine_args = engine_options(engine_args, vllm.__version__)
    phase("engine_start", version=vllm.__version__)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**engine_args), stat_loggers=loggers)
    phase("engine_ready")

    journal = OutputJournal()

    async def health(_: web.Request) -> web.Response:
        await engine.check_health()
        return web.json_response({"version": vllm.__version__, "pid": os.getpid()})

    async def generate(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        params = SamplingParams(
            max_tokens=body["max_tokens"], temperature=body.get("temperature", 0.0), seed=body.get("seed"),
            ignore_eos=body.get("ignore_eos", False), output_kind=RequestOutputKind.DELTA,
            top_p=body.get("top_p", 1.0), top_k=body.get("top_k", 0),
            detokenize=False,  # clients get token ids only; skips vLLM's per-step incremental detokenizer
        )
        resp = web.StreamResponse()
        await resp.prepare(request)
        journal.start(body)
        queue = asyncio.Queue()
        async def produce():
            first = True
            try:
                async for out in engine.generate({"prompt_token_ids": body["prompt_token_ids"]}, params,
                                                 request_id=body["request_id"]):
                    line = {"t": list(out.outputs[0].token_ids), "done": out.finished}
                    journal.append(body["request_id"], line["t"], line["done"])
                    if first:
                        line["cached"], first = out.num_cached_tokens, False
                    queue.put_nowait(line)
            except Exception as e:
                queue.put_nowait(e)
            finally:
                queue.put_nowait(None)
        producer = asyncio.create_task(produce())
        try:
            while (line := await queue.get()) is not None:
                if isinstance(line, Exception):
                    raise line
                await resp.write((json.dumps(line) + "\n").encode())
        finally:
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)
            rec = journal.records.get(body["request_id"])
            if rec is not None and not rec["done"]:
                journal.ack([body["request_id"]])
        await resp.write_eof()
        return resp

    async def utility(request: web.Request) -> web.Response:
        args = (await request.json()).get("args", [])
        method = request.match_info["method"]
        bound = float(os.environ.get("VEER_PAUSE_TIMEOUT_S", "60"))
        if method == "veer_ack_outputs":
            journal.ack(args[0])
            result = True
        else:
            result = await asyncio.wait_for(engine.engine_core.call_utility_async(method, *args), bound)
            if method == "veer_freeze" and result is not None:
                async def boundary():
                    while (records := journal.boundary(result)) is None:
                        await asyncio.sleep(0.001)
                    return records
                result = await asyncio.wait_for(boundary(), bound)
        return web.json_response({"result": result})

    async def rpc(request: web.Request) -> web.Response:
        args = (await request.json()).get("args", [])
        bound = float(os.environ.get("VEER_PAUSE_TIMEOUT_S", "60"))
        result = await asyncio.wait_for(engine.engine_core.call_utility_async(
            "veer_rpc", request.match_info["method"], args, bound), bound)
        return web.json_response({"result": result})

    app = web.Application(client_max_size=1 << 30)
    app.add_routes([web.get("/health", health), web.post("/generate", generate),
                    web.post("/utility/{method}", utility), web.post("/rpc/{method}", rpc)])
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    phase("listening", port=port)
    await asyncio.Event().wait()  # until killed; the router owns this process's lifetime


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--engine-args", required=True, help="JSON dict of vLLM AsyncEngineArgs")
    p.add_argument("--step-log", help="write one JSON line per engine step to this file")
    a = p.parse_args()
    phase("driver_start")
    asyncio.run(serve(a.port, json.loads(a.engine_args), a.step_log))


if __name__ == "__main__":
    main()
