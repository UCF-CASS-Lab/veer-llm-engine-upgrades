#!/usr/bin/env bash
# Lock (or reset) GPU clocks for measurement runs (constant clocks, recorded per run).
# Usage: SUDO_PW=... scripts/lock_clocks.sh <sm-mhz> <gpu-uuid>...   lock SM clock, memory clock at max
#        SUDO_PW=... scripts/lock_clocks.sh reset <gpu-uuid>...      restore default clock management
# The sudo password comes only from the caller's environment (sudo -S reads it per call); never store it.
set -euo pipefail
: "${SUDO_PW:?set SUDO_PW in the calling shell}"
what=$1
shift
as_root() { printf '%s\n' "$SUDO_PW" | sudo -S -p '' "$@" >/dev/null; }
for gpu in "$@"; do
  if [[ "$what" == reset ]]; then
    as_root nvidia-smi -i "$gpu" -rgc
    as_root nvidia-smi -i "$gpu" -rmc
  else
    mem=$(nvidia-smi -i "$gpu" --query-gpu=clocks.max.mem --format=csv,noheader,nounits)
    as_root nvidia-smi -i "$gpu" -lgc "$what,$what"
    as_root nvidia-smi -i "$gpu" -lmc "$mem,$mem"
  fi
  echo "$gpu: $(nvidia-smi -i "$gpu" --query-gpu=clocks.sm,clocks.mem,power.limit --format=csv,noheader) ($what)"
done
