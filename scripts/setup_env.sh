#!/usr/bin/env bash
# Create .venvs/vllm-<version>: that vLLM release from PyPI, plus veer (editable) and the adapter deps.
# Usage: scripts/setup_env.sh 0.31.0
set -euo pipefail
ver=${1:?usage: setup_env.sh <vllm-version>}
root=$(cd "$(dirname "$0")/.." && pwd)
env="$root/.venvs/vllm-$ver"

freeze="$root/envs/vllm-$ver.freeze.txt"
uv venv --python 3.12 "$env"
if [ -f "$freeze" ]; then  # a recorded environment: install exactly those versions (another machine, a later day)
  uv pip install --python "$env/bin/python" -r <(grep -v '^-e ' "$freeze")
  uv pip install --python "$env/bin/python" --no-deps -e "$root"
else
  uv pip install --python "$env/bin/python" "vllm==$ver"
  # cuda-python must match the CUDA major version torch was built with.
  cuda_major=$("$env/bin/python" -c 'import torch; print(torch.version.cuda.split(".")[0])')
  uv pip install --python "$env/bin/python" "cuda-python==$cuda_major.*" -e "$root[adapter]"
fi
cuda_major=$("$env/bin/python" -c 'import torch; print(torch.version.cuda.split(".")[0])')
# The allocator shim (veer/csrc/alloc_shim.cpp) is compiled by torch at first use, which needs ninja on PATH.
# Engines are started without activating the env, so build it here once; later loads find the cached library.
uv pip install --python "$env/bin/python" ninja
PATH="$env/bin:$PATH" "$env/bin/python" -c "
from torch.utils.cpp_extension import load
print('alloc shim:', load('veer_alloc_shim', ['$root/veer/csrc/alloc_shim.cpp'], with_cuda=False).__file__)"

"$env/bin/python" - "$ver" <<'PY'
import sys, vllm, importlib.metadata as md
assert vllm.__version__ == sys.argv[1], f"installed vllm {vllm.__version__} != requested {sys.argv[1]}"
eps = [e.value for e in md.entry_points(group="vllm.general_plugins") if e.name == "veer"]
assert eps == ["veer.vllm_adapter:register"], f"veer plugin entry point missing: {eps}"
PY

mkdir -p "$root/envs"
[ -f "$freeze" ] || uv pip freeze --python "$env/bin/python" > "$freeze"
grep -q "^\"$ver\":" "$root/configs/envs.yaml" 2>/dev/null ||
  echo "\"$ver\": .venvs/vllm-$ver" >> "$root/configs/envs.yaml"
echo "ready: $env (torch CUDA $cuda_major)"
