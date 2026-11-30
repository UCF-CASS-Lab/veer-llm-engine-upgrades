#!/usr/bin/env bash
# What the simulator reads, without the model weights: config and tokenizer files at the pinned revisions, and the
# fixed workloads, built from their pinned sources (scripts/make_workloads.py). No GPU.
#
#   scripts/download_sim_inputs.sh sharegpt    run_simulator.sh short: ShareGPT's source is 642 MB
#   scripts/download_sim_inputs.sh             everything long needs
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_CACHE=${HF_HUB_CACHE:-$PWD/assets/hf}
mkdir -p assets
get() {  # get <name> <repo type> <repo> <revision> <file ...>
  name=$1 type=$2 repo=$3 rev=$4; shift 4
  ln -sfn "$(.venv/bin/hf download --quiet --repo-type "$type" --revision "$rev" "$repo" "$@")" "assets/$name"
  echo "assets/$name"
}
get Qwen3-4B model Qwen/Qwen3-4B 1cfa9a7208912126459214e8b04321603b3df60c config.json tokenizer.json
get Qwen3-30B-A3B-FP8 model Qwen/Qwen3-30B-A3B-FP8 d206ba732169f29bb77fbf80fc2c4b81d4d30782 \
  config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt
if [ $# -eq 0 ] || [[ " $* " == *" openr1 "* ]] || [[ " $* " == *" openswe "* ]]; then
  get DeepSeek-V4-Flash model deepseek-ai/DeepSeek-V4-Flash 60d8d70770c6776ff598c94bb586a859a38244f1 \
    config.json generation_config.json tokenizer.json tokenizer_config.json
fi
get sharegpt dataset anon8231489123/ShareGPT_Vicuna_unfiltered 192ab2185289094fc556ec8ce5ce1e8e587154ca \
  ShareGPT_V3_unfiltered_cleaned_split.json
uv run -q --no-project --with pyarrow==21.0.0 --with tokenizers==0.22.1 --with huggingface_hub --with numpy \
  python scripts/make_workloads.py "$@"
sha256sum -c --ignore-missing configs/workloads.sha256
echo "simulator inputs ready"
