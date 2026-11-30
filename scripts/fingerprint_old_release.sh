#!/usr/bin/env bash
# Fingerprint one vLLM release for every model config in configs/model_configs/ (config.json only, no weights;
# FP_MODELS=<dir> names another directory of model configs, e.g. configs/model_configs_moe):
#   scripts/fingerprint_old_release.sh <ver> <out dir> [release date, YYYY-MM-DD]
# Uses the release's environment from configs/envs.yaml if there is one; otherwise installs the release into a
# throw-away env and deletes it afterwards; with a release date, its dependencies are resolved as of a week
# after that date (an old release does not import with today's transformers). Writes
# <out dir>/fingerprint_<ver>__<model>.json per model the release can build, and a .log per model.
# No GPU is visible or used: the model is built on the meta device. FP_GPU=<uuid> makes one visible, for a model
# whose constructor initializes CUDA (DeepSeek V4.1); the tensors are still built on the meta device.
set -uo pipefail
ver=$1 out=$2 day=${3:-}
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$out"; cd "$root"
env=$(grep "^\"$ver\":" configs/envs.yaml | awk '{print $2}'); keep=1
if [ -z "$env" ] || [ ! -x "$env/bin/python" ]; then
  env=".venvs/_fp-$ver"; keep=0; rm -rf "$env"
  newer=(); [ -n "$day" ] && newer=(--exclude-newer "$(date -d "$day + 7 days" +%F)")
  # FP_UV_ARGS: extra resolver arguments for releases PyPI can no longer satisfy as published (see REPRODUCE.md)
  { uv venv -q --python 3.12 "$env" && uv pip install -q --python "$env/bin/python" "${newer[@]}" ${FP_UV_ARGS:-} "vllm==$ver"; } > "$out/install_$ver.log" 2>&1 ||
    { echo "$ver: install failed"; rm -rf "$env"; exit 1; }
fi
models=${FP_MODELS:-configs/model_configs}
for m in "$models"/*/; do
  name=$(basename "$m")
  ( CUDA_VISIBLE_DEVICES="${FP_GPU:-}" PYTHONPATH="$root" timeout 600 "$env/bin/python" scripts/release_fingerprint.py "$models/$name" \
      "$out/fingerprint_${ver}__$name.json" > "$out/fingerprint_${ver}__$name.log" 2>&1 || rm -f "$out/fingerprint_${ver}__$name.json" ) &
done
wait
[ $keep -eq 0 ] && rm -rf "$env"
echo "$ver: $(ls "$out"/fingerprint_${ver}__*.json 2> /dev/null | wc -l) of $(ls -d "$models"/*/ | wc -l) models"
