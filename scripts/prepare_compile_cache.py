"""Pre-populate vLLM's compile cache for an experiment and put the weights in the OS page cache.

    .venv/bin/python scripts/prepare_compile_cache.py configs/exp/<name>.yaml [role ...]

For each release in the config (old and new, the new one with the config's `new_engine_args` and `new_env`) and
each role (default: vanilla), start an engine with exactly the experiment's settings, kill it, start it again, and
fail unless the second start loaded the compiled graphs from the cache. An attach engine needs a keeper that holds
a fresh engine's weights and KV, so for the attach role a fresh engine runs first and both attach starts use its
keeper. Logs go to results/<date>_<name>_compile_cache/.
"""

import asyncio
import datetime
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.run import clean, roles, start_keepers, stop  # noqa: E402
from veer.router import Router, gpus  # noqa: E402

# A second start hits the cache when it compiles nothing: torch.compile models load their AOT artifact instead of
# compiling; models vLLM does not torch.compile (DeepSeek V4 Flash) find their TileLang kernels in TileLang's cache.
COMPILES = ("Compiling a graph", "Dynamo bytecode transform", "Compiling model again", "TileLang begins to compile")
HIT = "Directly load AOT compilation"  # what a torch.compile model logs when it loads from the cache (a hit)


async def main(cfg_path: str, role_names: list[str], gpu: str | None = None, port_base: int | None = None) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    if gpu:
        cfg.pop("gpu", None)
        cfg["gpus"] = gpu.split(",")
    if port_base is not None:
        cfg["port_base"] = port_base
    if cfg.get("cold_compile_cache"):
        print("cold_compile_cache config: the compile cache is deliberately left empty")
        return
    out = ROOT / f"results/{datetime.date.today()}_{cfg['name']}_compile_cache"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(f"cat {ROOT / cfg['model']}/*.safetensors > /dev/null", shell=True, check=True)  # page cache
    r = Router({"log_dir": str(out), "gpus": gpus(cfg), "engine_args": cfg["engine_args"], "env": cfg.get("env", {}),
                "roles": roles(cfg), "driver_ports": [cfg["port_base"] + 1, cfg["port_base"] + 2]})
    targets = [(cfg["old"], cfg["engine_args"], cfg.get("env", {})),
               (cfg["new"], cfg["engine_args"] | cfg.get("new_engine_args", {}), cfg.get("env", {}) | cfg.get("new_env", {}))]
    for version, args, env in [t for i, t in enumerate(targets) if t not in targets[:i]]:
        r.config |= {"engine_args": args, "env": env}
        for role in role_names:
            clean(cfg)
            keepers = start_keepers(cfg, out) if role != "vanilla" else []
            for attempt in ("fresh", 1, 2) if role == "attach" else (1, 2):
                if role != "attach" and attempt == 2 and keepers:  # a fresh engine needs empty keepers
                    stop(keepers)
                    keepers = start_keepers(cfg, out)
                engine = r.start_engine(version, "fresh" if attempt == "fresh" else role)
                await engine.wait_ready()
                await engine.kill()
            stop(keepers)
            log = sorted(out.glob(f"driver_*_{version}_{role}.log"), key=lambda p: int(p.name.split("_")[1]))[-1]
            compiled = [c for c in COMPILES if c in log.read_text()]
            hit = not compiled
            print(f"{version} {role}: second start {'hit' if hit else 'MISSED'} the compile cache ({log.name}"
                  f"{'' if hit else ': ' + ', '.join(compiled)})")
            assert hit, f"compile cache miss on the second start; see {log}"


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("roles", nargs="*", default=["vanilla"])
    ap.add_argument("--gpu", help="comma-separated GPU UUIDs, one per TP rank")
    ap.add_argument("--port-base", type=int)
    a = ap.parse_args()
    asyncio.run(main(a.config, a.roles, a.gpu, a.port_base))
