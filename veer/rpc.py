"""Veer control RPCs: drain application errors, terminate on uncertain queues."""


def worker_call(worker, method, args):
    try:
        return {"value": getattr(worker, method)(*args)}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def collective(core, method, args, timeout):
    """EngineCore utility; never let an uncertain executor run another model step."""
    try:
        replies = core.model_executor.collective_rpc(worker_call, timeout=timeout, args=(method, args))
    except Exception as e:
        raise SystemExit(f"Veer uncertain collective {method}: {type(e).__name__}: {e}") from e
    errors = [x["error"] for x in replies if "error" in x]
    if errors:
        raise RuntimeError(f"{method}: all ranks drained: {errors}")
    return [x["value"] for x in replies]
