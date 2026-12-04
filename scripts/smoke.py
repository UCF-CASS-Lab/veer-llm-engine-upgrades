"""Smoke test: 10 greedy token-in/token-out generations through the public AsyncLLM API.

Run with a release env, on the free GPU:
    CUDA_VISIBLE_DEVICES=<uuid> .venvs/vllm-<ver>/bin/python scripts/smoke.py
Writes results/<date>_m0-smoke_<ver>/{engine.log,outputs.json,manifest.json}. The engine runs in a child
process so its full log (all vLLM processes) is captured and checked for the veer plugin.
"""

import asyncio
import datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "assets/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"  # must match scripts/download_assets.sh
SEED = 0
PROMPTS = [
    "The capital of France is",
    "Write a haiku about GPUs.",
    "Explain what a KV cache is in one sentence.",
    "1, 2, 3, 4,",
    "def fibonacci(n):",
    "The quick brown fox",
    "Translate to German: good morning",
    "List three prime numbers:",
    "In 1969, humans",
    "A short poem about the sea:",
]


async def generate() -> list[dict]:
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    tok = AutoTokenizer.from_pretrained(MODEL)
    args = AsyncEngineArgs(
        model=str(MODEL), seed=SEED, max_model_len=2048, gpu_memory_utilization=0.5,
        enable_prefix_caching=True, async_scheduling=False,
    )
    engine = AsyncLLM.from_engine_args(args)
    params = SamplingParams(temperature=0.0, max_tokens=32)

    async def one(i: int, text: str) -> dict:
        ids = tok(text)["input_ids"]
        out = None
        async for out in engine.generate({"prompt_token_ids": ids}, params, request_id=f"smoke-{i}"):
            pass
        toks = list(out.outputs[0].token_ids)
        return {"prompt": text, "prompt_token_ids": ids, "output_token_ids": toks, "output_text": tok.decode(toks)}

    try:
        return await asyncio.gather(*(one(i, p) for i, p in enumerate(PROMPTS)))
    finally:
        engine.shutdown()


def main() -> None:
    import vllm

    if sys.argv[1:] == ["--child"]:
        outputs = asyncio.run(generate())
        Path(os.environ["SMOKE_OUT"]).write_text(json.dumps(outputs, indent=1))
        return

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert gpu, "set CUDA_VISIBLE_DEVICES to the free GPU's UUID (nvidia-smi -L)"
    out_dir = ROOT / f"results/{datetime.date.today()}_m0-smoke_{vllm.__version__}"
    out_dir.mkdir(parents=True, exist_ok=True)
    start_time = datetime.datetime.now().isoformat(timespec="seconds")
    # spawn, not vLLM's default fork: a forked engine core inherits the plugin from the frontend, so only
    # spawn proves that the entry point loads it in a fresh engine-core process.
    env = {**os.environ, "SMOKE_OUT": str(out_dir / "outputs.json"), "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
    env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), os.environ.get("PATH", "")))
    with open(out_dir / "engine.log", "w") as log:
        rc = subprocess.run([sys.executable, __file__, "--child"], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    assert rc == 0, f"smoke child failed (exit {rc}); see {out_dir / 'engine.log'}"

    outputs = json.loads((out_dir / "outputs.json").read_text())
    assert len(outputs) == len(PROMPTS) and all(o["output_token_ids"] for o in outputs), "missing or empty outputs"
    plugin_pids = set(re.findall(r"veer plugin registered: vllm \S+, .*pid (\d+)", (out_dir / "engine.log").read_text()))
    assert len(plugin_pids) >= 2, f"veer plugin must load in frontend and engine core; saw pids {plugin_pids}"

    freeze = subprocess.run(["uv", "pip", "freeze", "--python", sys.executable], capture_output=True, text=True).stdout
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    smi = "nvidia-smi --query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,power.limit --format=csv,noheader"
    manifest = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": git("status", "--porcelain", "--", ".", ":!results").splitlines(),  # [] = clean
        "vllm": vllm.__version__, "model": "Qwen/Qwen3-0.6B", "model_revision": MODEL_REVISION, "seed": SEED,
        "gpu": subprocess.run(f"{smi} -i {gpu}", shell=True, capture_output=True, text=True).stdout.strip(),
        "plugin_pids": sorted(plugin_pids), "pip_freeze": freeze.splitlines(),
        "start_time": start_time,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for o in outputs:
        print(f"{o['prompt']!r} -> {o['output_text']!r}")
    print(f"OK: {len(outputs)} outputs, plugin loaded in pids {sorted(plugin_pids)}; {out_dir}")


if __name__ == "__main__":
    main()
