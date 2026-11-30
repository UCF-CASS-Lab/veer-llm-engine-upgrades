#!/usr/bin/env bash
# Run pytest in a release env on one GPU; keep the log and a manifest in results/<date>_<name>_<version>/.
# Usage: scripts/run_tests.sh <vllm-version> <name> <pytest args...>
#   e.g. scripts/run_tests.sh 0.31.0 m1-keeper -m gpu tests/test_keeper.py
set -euo pipefail
ver=$1 name=$2
shift 2
root=$(cd "$(dirname "$0")/.." && pwd)
gpu=${VEER_GPU:-$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)}
out="$root/results/$(date +%F)_${name}_${ver}"
mkdir -p "$out"

"$root/scripts/gpu_clean.sh" "$gpu"
{
  echo "git_commit: $(git -C "$root" rev-parse HEAD)"
  echo "git_dirty: $(git -C "$root" status --porcelain -- . ':!results' | tr '\n' ' ')"
  echo "vllm: $ver"
  echo "gpu: $(nvidia-smi --id="$gpu" --query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,power.limit --format=csv,noheader)"
  echo "start_time: $(date -Is)"
  echo "command: pytest $*"
} > "$out/manifest.txt"
cp "$root/envs/vllm-$ver.freeze.txt" "$out/pip_freeze.txt"
CUDA_VISIBLE_DEVICES=$gpu "$root/.venvs/vllm-$ver/bin/python" -m pytest -s -v -p no:cacheprovider "$@" 2>&1 | tee "$out/pytest.log"
