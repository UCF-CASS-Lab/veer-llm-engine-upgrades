#!/usr/bin/env bash
# Kill this user's stray Veer/vLLM processes, then check that the target GPU is empty.
# Never touches other users' processes: this machine is shared, and their GPUs are not ours.
# Usage: scripts/gpu_clean.sh [gpu-uuid]   (default: $VEER_GPU, else the first GPU)
set -euo pipefail
gpu=${1:-${VEER_GPU:-$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)}}
max_used_mib=500

# Our processes for this GPU: a release-env python or a veer module (router, keeper), started with
# CUDA_VISIBLE_DEVICES=<this GPU> (bench and the router always set it). Matching is anchored at the start
# of the command line so shells or installers that merely mention these paths are not matched; it is
# scoped by GPU so runs on other GPUs survive. Not bench: bench.run calls this script.
ours='^[^ ]*(\.venvs/vllm-[^/ ]+/bin/python[^ ]*|python[^ ]*( -[^ ]+)* -m veer\.)'
for sig in TERM KILL; do
  for pid in $(pgrep -u "$USER" -f "$ours"); do
    # the target GPU anywhere in the process's (comma-separated) CUDA_VISIBLE_DEVICES: TP engines see several
    if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qE "^CUDA_VISIBLE_DEVICES=(.*,)?$gpu(,.*)?$"; then
      echo "$sig $pid: $(ps -o cmd= -p "$pid" | cut -c1-100)"
      kill -"$sig" "$pid" 2>/dev/null || true
    fi
  done
  sleep 5
done

# Any of our processes still holding the target GPU (e.g. started some other way) are killed too.
for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v g="$gpu" '$1==g {print $2}'); do
  owner=$(ps -o user= -p "$pid" || true)
  if [[ "$owner" == "$USER" ]]; then
    echo "killing $pid on $gpu: $(ps -o cmd= -p "$pid" | cut -c1-120)"
    kill -KILL "$pid" || true
  fi
done

# A killed engine's CUDA teardown can take several seconds for a GPU full of KV: poll up to 60 s, then fail.
for _ in $(seq 60); do
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v g="$gpu" '$1==g {print $2}')
  used=$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
  [[ -z "$apps" && "$used" -le "$max_used_mib" ]] && break
  sleep 1
done
if [[ -n "$apps" || "$used" -gt "$max_used_mib" ]]; then
  echo "GPU $gpu NOT empty: ${used} MiB used, processes: ${apps:-none}" >&2
  [[ -n "$apps" ]] && ps -o pid,user,cmd -p "$(echo $apps | tr ' ' ,)" >&2
  exit 1
fi
echo "GPU $gpu empty (${used} MiB used)"
