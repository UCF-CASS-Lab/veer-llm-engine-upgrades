#!/usr/bin/env bash
# Download models and dataset at pinned revisions into the HF cache, link them under assets/,
# and check sha256 of every file against configs/asset_checksums.sha256 (committed). Files not yet listed
# there (a newly pinned asset) are hashed and appended, loudly; listed files must match.
# Usage: scripts/download_assets.sh [name ...]  (run from anywhere; needs the tools env: uv sync --extra tools)
# With names, only those assets are fetched and checked (a machine that runs one platform needs only its models).
# VEER_SHARED_HF=<an HF hub cache others maintain>: an asset whose pinned snapshot is already there is linked
# from it, not downloaded again; its files are checksummed like any other.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
hf="$root/.venv/bin/hf"
sums="$root/configs/asset_checksums.sha256"
# Project-local HF cache by default: the shared ~/.cache/huggingface on this machine has root-owned
# entries that hf cannot lock. Override with HF_HUB_CACHE to reuse another writable cache.
export HF_HUB_CACHE=${HF_HUB_CACHE:-$root/assets/hf}
mkdir -p "$root/assets"

# name | repo type | repo | revision (commit sha) | files (empty = whole repo)
assets=(
  "Qwen3-0.6B|model|Qwen/Qwen3-0.6B|c1899de289a04d12100db370d81485cdf75e47ca|"
  "sharegpt|dataset|anon8231489123/ShareGPT_Vicuna_unfiltered|192ab2185289094fc556ec8ce5ce1e8e587154ca|ShareGPT_V3_unfiltered_cleaned_split.json"
  "Qwen3-4B|model|Qwen/Qwen3-4B|1cfa9a7208912126459214e8b04321603b3df60c|"
  "Qwen3-30B-A3B-FP8|model|Qwen/Qwen3-30B-A3B-FP8|d206ba732169f29bb77fbf80fc2c4b81d4d30782|"
  "DeepSeek-V4-Flash|model|deepseek-ai/DeepSeek-V4-Flash|60d8d70770c6776ff598c94bb586a859a38244f1|"
)
if [ $# -gt 0 ]; then  # only the named assets
  want=" $* "; sel=()
  for a in "${assets[@]}"; do [[ $want == *" ${a%%|*} "* ]] && sel+=("$a"); done
  [ ${#sel[@]} -eq $# ] || { echo "unknown asset among: $*" >&2; exit 1; }
  assets=("${sel[@]}")
fi

for a in "${assets[@]}"; do
  IFS='|' read -r name type repo rev files <<<"$a"
  # shellcheck disable=SC2086  # $files is a space-separated file list
  shared="${VEER_SHARED_HF:-}/${type}s--${repo//\//--}/snapshots/$rev"
  if [ -n "${VEER_SHARED_HF:-}" ] && [ -d "$shared" ]; then
    path=$shared; echo "$name: using the shared copy"
  else
    path=$("$hf" download --quiet --repo-type "$type" --revision "$rev" "$repo" $files)
  fi
  ln -sfn "$path" "$root/assets/$name"
  echo "$name -> $path"
done

cd "$root"
touch "$sums"
names=$(printf 'assets/%s/\n' "${assets[@]%%|*}")
listed=$(grep -F -f <(echo "$names") "$sums" || true)   # nothing listed yet for a newly pinned asset
[ -z "$listed" ] || sha256sum --quiet -c - <<< "$listed"
echo "listed checksums OK ($sums)"
for a in "${assets[@]}"; do
  name=${a%%|*}
  for f in $(find -L "assets/$name" -type f ! -path '*/.cache/*' | sort); do
    if ! grep -q "  $f\$" "$sums"; then
      echo "WARNING: $f was not in $sums; adding its sha256. Commit it." >&2
      sha256sum "$f" >> "$sums"
    fi
  done
done
# The fixed workloads of the experiments: rows picked with a fixed seed from pinned
# sources (ShareGPT above; OpenR1-Math-220k and Open-SWE-Traces at their pinned revisions, fetched by the script).
if [[ ! -f assets/workloads/openswe.jsonl ]]; then
  uv run -q --no-project --with pyarrow==21.0.0 --with tokenizers==0.22.1 --with huggingface_hub --with numpy \
    python scripts/make_workloads.py
fi
echo "assets ready"
