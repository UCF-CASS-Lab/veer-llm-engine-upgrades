"""Size the static headroom from the release that is running, not from the one that will replace it.

    .venv/bin/python scripts/size_headroom.py --stock <stock run> <run> [<run> ...] [--margin 0.25] [--gpu-total-mib N]

The headroom must hold the new release's own memory (CUDA context, activations, CUDA graphs, communication buffers;
the weights and the KV cache are the keeper's). The next release is not known when the pool is chosen, so the rule
uses the running release's own memory P, measured under load: the GPU memory in use while it serves alone, less its
weights (its log: `Model loading took`) and its KV pool. The pool leaves room for one more P and a margin m for a
release that needs more: pool = ⌊(allocatable − weights − (2 + m) · P) ÷ block⌋, at most the stock pool. Allocatable is
`nvidia-smi`'s total less the driver's reserved memory (unless `--gpu-total-mib` is given); P is the largest over GPUs
and runs; m is a policy (default 25%).

<stock run>: stock vLLM with the experiment's settings and no fixed pool (`stock_<platform>`, mode `reference`): its
pool is the upper bound. <run>: keeper-backed runs under load (the `size_<platform>` runs): P is taken in the minute
before the new release launches. Their Veer upgrade is the check: the new release's own memory, against (1 + m) · P,
and what the peak during the upgrade would leave free at the chosen pool. Runs with failed requests are refused. Bytes
per block are measured: the NVML jump while the old release allocates its KV pool, divided by its blocks.
"""

import argparse
import json
import math
import re
import statistics
import subprocess
from pathlib import Path


def phases(d: Path) -> list[dict]:
    return [json.loads(l) for l in (d / "router_phases.jsonl").read_text().splitlines()]


def nvml(d: Path) -> list[dict]:
    return [json.loads(l) for l in (d / "nvml.jsonl").read_text().splitlines()]


def need_mib(d: Path) -> list[float]:
    """Per GPU: peak usage while both releases run, minus the level before the new release's launch."""
    ph = phases(d)
    launches = [x["t"] for x in ph if x["phase"] == "engine_launch"]
    assert len(launches) >= 2, f"{d}: no second engine_launch phase (not a Veer run?)"
    t0, t1 = launches[1], next(x["t"] for x in ph if x["phase"] == "old_killed")
    ready = next(x["t"] for x in ph if x["phase"] == "old_ready")
    assert t0 - ready >= 5, f"{d}: the new release launched {t0 - ready:.1f} s after the old one was ready; no baseline"
    s = nvml(d)
    n = len(s[0]["per_gpu_mib"])
    before = [[x["per_gpu_mib"][g] for x in s if max(t0 - 30, ready + 2) <= x["t"] < t0] for g in range(n)]
    during = [[x["per_gpu_mib"][g] for x in s if t0 <= x["t"] <= t1] for g in range(n)]
    assert all(before) and all(during), f"{d}: no NVML samples around the preparation"
    return [max(during[g]) - statistics.median(before[g]) for g in range(n)]


def mib_per_block(d: Path) -> float:
    """Per-GPU bytes of one KV block, from the NVML jump while the old release allocates its pool."""
    ph = [json.loads(m) for m in re.findall(r"VEER_PHASE (\{.*\})", next(d.glob("driver_1_*.log")).read_text())]
    k0 = min(x["t"] for x in ph if x["phase"] == "kv_init_start")
    done = [x for x in ph if x["phase"] == "kv_init_done"]
    k1, blocks = max(x["t"] for x in done), done[0]["num_blocks"]
    s = nvml(d)
    n = len(s[0]["per_gpu_mib"])
    jump = [statistics.median(x["per_gpu_mib"][g] for x in s if k1 + 0.2 <= x["t"] < k1 + 1.2)
            - statistics.median(x["per_gpu_mib"][g] for x in s if k0 - 1.0 <= x["t"] < k0) for g in range(n)]
    return statistics.median(jump) / blocks


def stock_blocks(d: Path) -> int:
    """The pool stock vLLM chose: its `GPU KV cache size` line, in blocks."""
    cfg = json.loads((d / "router_config.json").read_text())
    assert "num_gpu_blocks_override" not in cfg["engine_args"], f"{d}: has a fixed pool, not a stock start"
    m = re.search(r"GPU KV cache size: ([\d,]+) tokens", next(d.glob("driver_1_*.log")).read_text())
    return int(m.group(1).replace(",", "")) // cfg["engine_args"]["block_size"]


def window(d: Path) -> tuple[float, float]:
    """From the new release's launch until the old release has exited."""
    ph = phases(d)
    return [x["t"] for x in ph if x["phase"] == "engine_launch"][1], next(x["t"] for x in ph if x["phase"] == "old_killed")


def peak_mib(d: Path) -> list[float]:
    """Per GPU, the most memory in use while both releases were on it."""
    t0, t1 = window(d)
    s = [x for x in nvml(d) if t0 <= x["t"] <= t1]
    return [max(x["per_gpu_mib"][g] for x in s) for g in range(len(s[0]["per_gpu_mib"]))]


def pool(d: Path) -> int:
    """The run's fixed KV pool; a run with failed requests is refused (its peak is capped by an out-of-memory)."""
    summary = d / "summary.json"
    assert not summary.exists() or json.loads(summary.read_text())["n_failed"] == 0, f"{d}: failed requests"
    return json.loads((d / "router_config.json").read_text())["engine_args"]["num_gpu_blocks_override"]


def gpu_total_mib() -> float:
    """What processes can allocate on one GPU: nvidia-smi's total less the driver's reserved memory (481 MiB on the
    RTX PRO 4000), which NVML's v2 `used` never includes and no allocation can get."""
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total,memory.reserved", "--format=csv,noheader,nounits"],
                                  text=True)
    totals = {float(t) - float(r) for t, r in (line.split(",") for line in out.strip().splitlines())}
    assert len(totals) == 1, f"GPUs of different sizes on this machine: {sorted(totals)}; pass --gpu-total-mib"
    return totals.pop()


def own_mib(d: Path) -> float:
    """The old release's own memory under load: in use in the minute before the new release launches, less its
    weights and its KV pool (largest GPU)."""
    launch = window(d)[0]
    s = [x for x in nvml(d) if launch - 60 <= x["t"] < launch]
    weights = float(re.search(r"Model loading took ([\d.]+) GiB", next(d.glob("driver_1_*.log")).read_text()).group(1))
    return max(max(x["per_gpu_mib"][g] for x in s) for g in range(len(s[0]["per_gpu_mib"]))) - weights * 1024 - pool(d) * mib_per_block(d)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stock", required=True, help="run directory of stock vLLM without a fixed pool")
    p.add_argument("runs", nargs="+", help="keeper-backed runs under load on the same platform (size_<platform>)")
    p.add_argument("--margin", type=float, default=0.25, help="room for a release that needs this much more of its own")
    p.add_argument("--gpu-total-mib", type=float, help="memory of one GPU; default: nvidia-smi on this machine")
    p.add_argument("--stock-blocks", type=int, help="the stock pool in blocks, for a model whose logged KV cache size in "
                   "tokens is not blocks x block size (DeepSeek V4 Flash: several KV cache groups); default: from --stock")
    a = p.parse_args()
    runs = list(map(Path, a.runs))
    stock, total = a.stock_blocks or stock_blocks(Path(a.stock)), a.gpu_total_mib or gpu_total_mib()
    weights = 1024 * float(re.search(r"Model loading took ([\d.]+) GiB", next(runs[0].glob("driver_1_*.log")).read_text()).group(1))
    per_block = max(mib_per_block(r) for r in runs)
    own = {r: own_mib(r) for r in runs}
    big = max(own.values())
    blocks = min(stock, math.floor((total - weights - (2 + a.margin) * big) / per_block))
    print(f"allocatable {total:.0f} MiB per GPU, weights {weights:.0f}, KV block {per_block:.3f}; running release's own "
          f"memory under load {big:.0f} MiB, margin {a.margin:.0%}")
    print(f"num_gpu_blocks_override: {blocks} ({100 * (1 - blocks / stock):.1f}% below stock {stock})")
    for r in runs:  # the check: did the new release stay within (1 + m) P, and what would its peak leave free?
        new = max(need_mib(r))
        free = total - (max(peak_mib(r)) + (blocks - pool(r)) * per_block)
        print(f"  {r.name}: old release's own {own[r]:.0f} MiB, new release's own {new:.0f} ({new / own[r]:.2f}x; "
              f"allowed {1 + a.margin:.2f}x of {big:.0f}); its peak would leave {free:.0f} MiB free at {blocks}")

if __name__ == "__main__":
    main()
