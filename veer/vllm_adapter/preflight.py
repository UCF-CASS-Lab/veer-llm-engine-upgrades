"""Preflight: can the new release reuse the old engine's weights and KV? Runs in the new release's env.

    .venvs/vllm-<new>/bin/python -m veer.vllm_adapter.preflight --engine-args '{...}'

Builds the new release's model on the meta device (no weights, no KV) and checks it against the keeper's
weight table, and predicts the KV layout from the release family (KV_LAYOUT, verified in) plus its semantics (attention backends, KV dtypes, KV layout). With tensor parallelism
it starts one process per rank in a gloo group, and each checks its own shard against its GPU's keeper.
Prints one JSON line: {"weights": [...], "kv": [...], "kv_translate": [...]} (every rank).
Only kv_translate reasons means translation can be attempted; all lists empty means
reusable. The router runs it before the upgrade so the mode can be chosen without a wasted engine start;
the attach engine still checks both for real, so a wrong prediction fails loudly, not silently.
"""

import argparse
import json
import queue

import torch

from veer.client import Keeper
from veer.vllm_adapter import KV_LAYOUT, kv, load_shim
from veer.xlate_plan import handoff_reasons


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def check_rank(engine_args: dict, rank: int, world: int, port: int) -> dict:
    import vllm
    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.model_executor.model_loader.utils import initialize_model

    keeper = Keeper(rank)
    table = keeper.call("get", key="weight_table")["value"]
    old_kv = keeper.call("get", key="kv_descriptor")["value"]
    from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment

    from veer.driver import engine_options
    engine_args = engine_options(engine_args, vllm.__version__)
    config = AsyncEngineArgs(**engine_args).create_engine_config()
    with set_current_vllm_config(config):  # model construction asks for the process groups (CPU, gloo)
        init_distributed_environment(world, rank, f"tcp://127.0.0.1:{port}", rank, backend="gloo")
        ensure_model_parallel_initialized(world, 1)
    with set_current_vllm_config(config), load_shim().set_default_torch_dtype(config.model_config.dtype), load_shim().meta_build("cpu"):
        model = initialize_model(vllm_config=config, model_config=config.model_config)
        semantics = kv.kv_semantics(model, config.cache_config)
    kv.scale_context(model, keeper.call("get", key="weight_image_version")["value"], vllm.__version__)
    table = kv.adapt_weight_table(model, table)
    quantized = config.model_config.quantization is not None
    weights = kv.weight_mismatches(model, table, missing_ok=quantized)
    if weights and quantized:  # as the attach loader: judge it after the new release's own post-processing
        with set_current_vllm_config(config), load_shim().set_default_torch_dtype(config.model_config.dtype):
            weights = kv.weight_mismatches(load_shim().post_process_on_meta(model, config.model_config), table,
                                           missing_ok=True)

    weights += load_shim().older_weight_reasons(model, vllm.__version__)
    state = load_shim().weight_state(model)
    if state and state != keeper.call("get", key="weight_state")["value"]:
        weights.append("FP8 weight kernel/format changed")
    family = ".".join(vllm.__version__.split(".")[:2])
    old_layout = "one-buffer" if len({layer["alloc"] for layer in old_kv["layers"]}) == 1 else "per-layer"
    kv_reasons = []
    if KV_LAYOUT[family] != old_layout:
        kv_reasons.append(f"KV layout: old engine {old_layout}, vLLM {vllm.__version__} {KV_LAYOUT[family]}")
    if config.cache_config.block_size != old_kv["block_size"]:
        kv_reasons.append(f"block size {config.cache_config.block_size} vs {old_kv['block_size']}")
    if config.cache_config.num_gpu_blocks_override != old_kv["num_blocks"]:
        kv_reasons.append(f"block count {config.cache_config.num_gpu_blocks_override} vs {old_kv['num_blocks']}")
    old_sem = kv.canonical_semantics(old_kv["semantics"])
    if [any(d.startswith("fp8") for d in s["kv_dtypes"]) for s in (old_sem, semantics)] == [False, True]:
        weights += checkpoint_kv_scales(config.model_config)
    if semantics["layout"] == "unresolved":  # vLLM resolves it in the engine core; the attach engine checks it
        old_sem.pop("layout", None)
        semantics.pop("layout")
    if semantics != old_sem:
        kv_reasons.append(f"KV semantics {semantics} vs {old_sem}")
    dims = kv.kv_dims(backends=semantics["backends"])
    if old_kv.get("logical_dims") != dims:
        kv_reasons.append(f"KV axes {old_kv.get('logical_dims')} vs {dims}")
    translate = []
    from veer.kvxlate import grouped
    if kv_reasons and grouped.is_grouped(old_kv):  # overlaid page groups (DeepSeek V4): decided page by page
        records = keeper.call("get", key="pool/kv_cache")["value"]
        try:
            with set_current_vllm_config(config):
                predicted = load_shim().predict_kv_pages(config)
            assert predicted is not None, "the new release's KV cache has a single group"
            new_kv = {**predicted, "semantics": semantics,
                      "page_format": load_shim().kv_page_format(model, config.cache_config)}
            refused = grouped.reasons(old_kv, new_kv, records, [(0, predicted["allocation_bytes"])])
        except (AssertionError, ValueError, KeyError, TypeError) as e:
            refused = [f"grouped KV prediction failed: {e}"]
        if refused:
            kv_reasons.extend(f"translation refused: {x}" for x in refused)
        else:
            moved = sum(old_kv["pages"][n]["offset"] != p["offset"] for n, p in predicted["pages"].items())
            translate, kv_reasons = [f"KV pages move within blocks ({moved} of {len(predicted['pages'])} layers; "
                                     f"group order {grouped.group_map(old_kv, predicted)})"] + kv_reasons, []
    elif kv_reasons:
        records = keeper.call("get", key="pool/kv_cache")["value"]
        try:
            layout, _ = kv.translation_layout(old_kv, records)
            geometry = load_shim().kv_geometry(model)
            assert geometry == [(layout.num_kv_heads, layout.head_size)] * len(old_kv["layers"]), "KV head/layer geometry differs"
            assert config.cache_config.block_size == layout.block_size, "KV block size differs"
            assert config.cache_config.num_gpu_blocks_override >= layout.num_blocks, "KV block count shrinks"
            known = kv.KNOWN_BACKENDS
            assert set(semantics["backends"]) and set(semantics["backends"]) <= known, "unsupported target KV backend"
            assert set(old_sem["backends"]) <= known, "unsupported source KV backend"
            dtypes = {"auto", "bfloat16", "float16", "fp8", "fp8_e4m3", "fp8_e5m2"}
            assert set(semantics["kv_dtypes"]) <= dtypes, "unsupported target KV dtype"
            assert set(old_sem["kv_dtypes"]) <= dtypes, "unsupported source KV dtype"
            translate, kv_reasons = kv_reasons, []
        except (AssertionError, ValueError, KeyError, TypeError) as e:
            kv_reasons.append(f"translation refused: {e}")
    return {"weights": weights[:20], "kv": kv_reasons + handoff_reasons(engine_args), "kv_translate": translate}


def checkpoint_kv_scales(model_config) -> list[str]:
    """A 16-bit KV engine's weight image holds KV scales of 1.0, so an FP8 target loads a checkpoint that has its own."""
    from vllm.transformers_utils.config import get_safetensors_params_metadata
    try:
        names = get_safetensors_params_metadata(model_config.model, revision=model_config.revision)
    except Exception as e:
        return [f"checkpoint tensor list unreadable: {e}"]
    if not names:
        return ["checkpoint tensor list unreadable"]
    scales = ("k_scale", "v_scale", "kv_scale", "k_proj.output_scale", "v_proj.output_scale")
    return ["checkpoint KV scales: the 16-bit weight image holds 1.0"] if any(n.endswith(scales) for n in names) else []


def _rank(engine_args: dict, rank: int, world: int, port: int, out) -> None:
    out.put((rank, check_rank(engine_args, rank, world, port)))


def check(engine_args: dict) -> dict:
    """All ranks; each rank's reasons are prefixed with it when there is more than one."""
    world = engine_args.get("tensor_parallel_size", 1)
    if world == 1:
        return check_rank(engine_args, 0, 1, _free_port())
    import torch.multiprocessing as mp

    ctx, port = mp.get_context("spawn"), _free_port()
    out = ctx.Queue()
    procs = [ctx.Process(target=_rank, args=(engine_args, r, world, port, out)) for r in range(world)]
    for proc in procs:
        proc.start()
    results: dict = {}
    while len(results) < world:  # fail fast: a rank that dies (e.g. an op the meta device lacks) puts nothing
        try:
            rank, res = out.get(timeout=5)
            results[rank] = res
        except queue.Empty:
            dead = [r for r, proc in enumerate(procs) if proc.exitcode not in (None, 0)]
            if dead:  # the others would wait for it at the rendezvous, and exit waits for them: kill them
                for proc in procs:
                    proc.kill()
            assert not dead, f"preflight ranks {dead} failed; see the traceback above"
    for proc in procs:
        proc.join()
    return {key: [f"rank {r}: {x}" for r in sorted(results) for x in results[r][key]][:20] for key in ("weights", "kv", "kv_translate")}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--engine-args", required=True)
    print(json.dumps(check(json.loads(p.parse_args().engine_args))), flush=True)
