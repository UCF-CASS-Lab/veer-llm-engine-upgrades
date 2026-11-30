#!/usr/bin/env bash
# Single-instance runs on one platform. Finished runs are skipped, so a stopped stage resumes.
#
#   scripts/run_experiments.sh <platform> short    one load point, every method
#   scripts/run_experiments.sh <platform> long     all of the platform's runs
#
# Platforms:
#   moe30tp4   Qwen3-30B-A3B-FP8, TP=4, EP=4, 4x RTX PRO 4000, vLLM 0.30.0 -> 0.31.0
#   dsv4       DeepSeek-V4-Flash, TP=4, EP=4, 4x GH200,        vLLM 0.30.0 -> 0.31.0
#   moe28      Qwen3-30B-A3B-FP8, 1x GH200,                    vLLM 0.28.0 -> 0.29.0
# Stages, which short and long are made of, in order:
#   prep       the compile cache of the engines (no run needs it twice)
#   calibrate  each workload's capacity on stock vLLM, which fixes what 30/50/80% load mean
#   cell       ShareGPT at 50% load: no upgrade at the SLO reference load and at 50%, Veer and every baseline
#   matrix     every workload and load
#   adaptive   moe30tp4 only: the adaptive gate at every cell
#   seeds      dsv4 only: restart runs, seeds 1 and 2
# GPUS=<uuid,uuid,...>: the GPUs to use (default: the first ones nvidia-smi lists).
# DRY=1: print the runs to do, and do nothing.
# With SUDO_PW set, GPU clocks are locked (RTX: 1350 MHz; elsewhere set CLOCK_MHZ); otherwise a warning is printed.
set -uo pipefail
cd "$(dirname "$0")/.."
usage="usage: run_experiments.sh moe30tp4|dsv4|moe28 short|long|prep|calibrate|cell|matrix|adaptive|seeds"
tag=${1:?$usage}
stage=${2:?$usage}
case $tag in moe30tp4|dsv4) n=4 ;; moe28) n=1 ;; *) echo "unknown platform $tag"; exit 1 ;; esac
G=${GPUS:-$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -"$n" | paste -sd,)}
C=configs/exp L=results/_logs; mkdir -p $L
PY=${DRY:+echo would run} PY=${PY:-.venv/bin/python}
R="$PY -m bench.run"

have() { ls -d results/*_"$1" > /dev/null 2>&1; }
run() {  # run <config> <mode> <seed>: one run unless it exists
  have "$(echo "$1" | tr _ -)-${2}_$3" || $R $C/$1.yaml --modes "$2" --seeds "$3" --gpu "$G"
}
base() {  # the tag of a workload's no-upgrade and baseline runs
  if [ "$tag" = dsv4 ] && [ "$1" != sharegpt ]; then echo dsv4r; else echo "$tag"; fi
}
knee() {  # the SLO reference: 100% of capacity; OpenSWE its peak, 32 agents (DeepSeek-V4-Flash: its 100% config)
  if [ "$1" = openswe ] && [ "$tag" != dsv4 ]; then echo a32; else echo 100; fi
}
modes() {  # the methods with runs of the base tag; Veer's unpaced runs carry the tag <tag>nogate
  if [ "$tag" = moe30tp4 ] || [ "$(base "$1")" = dsv4r ]; then echo steady shadow drain restart ckpt
  else echo steady drain restart ckpt; fi
}
calibrate() {
  t=$(base "$1")
  have "sim-$t-$1-50_calibration-vanilla_0" || $R $C/sim_${t}_$1_50.yaml --calibrate --modes steady --seeds 0 --gpu "$G"
}
cell() {  # cell <workload> <load>
  t=$(base "$1")
  for m in $(modes "$1"); do run "sim_${t}_$1_$2" "$m" 0; done
  run "sim_${tag}nogate_$1_$2" shadow 0
  [ "$t" = "$tag" ] || run "sim_${tag}_$1_$2" steady 0
}
prep() {
  have "sim-$tag-sharegpt-50_compile_cache" || $PY scripts/prepare_compile_cache.py \
    $C/sim_${tag}_sharegpt_50.yaml vanilla fresh attach --gpu "$G"
}
one_cell() {
  run "sim_${tag}_sharegpt_100" steady 0
  cell sharegpt 50
}
matrix() {
  for wl in sharegpt openr1 openswe; do
    run "sim_$(base $wl)_${wl}_$(knee $wl)" steady 0
    for pct in 30 50 80; do cell $wl $pct; done
  done
  # Beyond capacity, for the simulator's calibration (GH200 platforms)
  if [ "$tag" = dsv4 ]; then run sim_dsv4_sharegpt_120 steady 0; fi
  if [ "$tag" = moe28 ]; then
    for wl in sharegpt openr1; do for pct in 120 150 200; do run "sim_moe28_${wl}_$pct" steady 0; done; done
  fi
}
adaptive() {
  [ "$tag" = moe30tp4 ] || { echo "the live adaptive runs are moe30tp4's"; return 1; }
  for wl in sharegpt openr1 openswe; do for pct in 30 50 80; do
    run "sim_moe30tp4adapt_${wl}_$pct" shadow 0
  done; done
}
seeds() {
  [ "$tag" = dsv4 ] || { echo "only DeepSeek-V4-Flash uses several seeds"; return 1; }
  for s in 0 1 2; do for m in drain restart; do run sim_dsv4_openr1_50 "$m" "$s"; done; done
}

if [ -n "${SUDO_PW:-}" ] && [ -n "${CLOCK_MHZ:-}" -o "$tag" = moe30tp4 ]; then
  scripts/lock_clocks.sh "${CLOCK_MHZ:-1350}" ${G//,/ } | cut -c1-60
  trap 'scripts/lock_clocks.sh reset ${G//,/ } | cut -c1-60' EXIT
else
  echo "WARNING: GPU clocks are not locked (they are recorded per run)"
fi

case $stage in
short)
  { prep; calibrate sharegpt; one_cell; } 2>&1 | tee -a "$L/${tag}_short.log" ;;
long)
  { prep
    for wl in sharegpt openr1 openswe; do calibrate $wl; done
    matrix
    if [ "$tag" = moe30tp4 ]; then adaptive; fi
    if [ "$tag" = dsv4 ]; then seeds; fi
  } 2>&1 | tee -a "$L/${tag}_long.log" ;;
prep) prep ;;
calibrate) for wl in sharegpt openr1 openswe; do calibrate $wl; done ;;
cell) one_cell 2>&1 | tee -a "$L/${tag}_cell.log" ;;
matrix) matrix 2>&1 | tee -a "$L/${tag}_matrix.log" ;;
adaptive) adaptive 2>&1 | tee -a "$L/${tag}_adaptive.log" ;;
seeds) seeds 2>&1 | tee -a "$L/${tag}_seeds.log" ;;
*) echo "unknown stage $stage"; exit 1 ;;
esac
grep -L '"n_failed": 0' results/*_sim-"$tag"*/summary.json 2> /dev/null | sed 's/^/FAILED REQUESTS: /' || true
