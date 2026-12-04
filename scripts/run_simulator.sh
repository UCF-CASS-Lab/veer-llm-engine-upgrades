#!/usr/bin/env bash
# Fleet simulator benchmarks. CPU only. Needs scripts/download_sim_inputs.sh.
#
#   scripts/run_simulator.sh short      16 RTX instances on ShareGPT at 50% load
#   scripts/run_simulator.sh long       all fleets: bounds, fleet64, scaling
#
# From the recorded calibrations (recorded/simulator/calibrations/). Parts of long:
#   bounds     the fleets' SLO bounds: the 64-instance no-upgrade fleet at 100% load
#   fleet64       64 instances at 50% load, three workloads, both GH200 platforms
#   scaling      8..256 RTX instances on ShareGPT at 50% load
# From the GPU runs in results/ (your own runs):
#   calibrate  fit each platform and workload on its single-instance runs
#   validate   replay the seed-0 runs at N = 1
#
# Set JOBS (default 16) to the runs to simulate at once, and CALIBRATIONS=results to start fleets from `calibrate`'s output.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
JOBS=${JOBS:-16}
CALIBRATIONS=${CALIBRATIONS:-recorded}
FLEET="$PY scripts/run_fleet.py --calibrations $CALIBRATIONS --jobs $JOBS"
METHODS=shadow,drain,restart,llumnix

tag_of() {  # platform workload -> the tag of its single-instance runs
  if [ "$1" = dsv4 ] && [ "$2" != sharegpt ]; then echo dsv4r; else echo "$1"; fi
}
score() (
  mkdir -p out/data/simulator
  FLEET="$FLEET --search --bounds out/data/simulator/fleet_slo_bounds_64.json"
  { fleet64; scaling; } | tee out/data/simulator/fleet_scores.txt
)
bounds() {
  mkdir -p out/data/simulator
  $PY scripts/fleet_slo_bounds_sim.py --instances 64 --calibrations "$CALIBRATIONS"
  $PY scripts/fleet_slo_bounds_sim.py --instances 64 --load 90 --platforms moe28-openr1 --calibrations "$CALIBRATIONS"  # 100% queues without end
  $PY - <<'PY'
import json
b = json.load(open("out/data/simulator/fleet_slo_bounds_64.json"))
b["moe28-openr1"] = {**json.load(open("out/data/simulator/fleet_slo_bounds_64_load90.json"))["moe28-openr1"], "load": 90}
json.dump(b, open("out/data/simulator/fleet_slo_bounds_64.json", "w"), indent=1)
PY
}
fleet64() {
  for p in dsv4 moe28; do
    $FLEET "$p" --instances 64 --workloads sharegpt,openr1,openswe --loads 50 \
      --strategies $METHODS --ks 8,12,16,24,32,48,64 --seeds 0 --finish 3600 --steady-s 3600
  done
}
scaling() {  # the plotted k of each fleet size
  fleet() { $FLEET moe30tp4 --instances "$1" --workloads sharegpt --loads 50 --strategies $METHODS --ks "$2" --seeds 0 ${3:-}; }
  fleet 8 1,2,4,8 --compact
  fleet 16 2,3,4,6,8,12,16
  fleet 32 2,3,4,6,8,12,16,24,32
  fleet 64 2,3,4,6,8,12,16,24,32,48,64
  fleet 128 4,6,8,12,16,24,32,48,64,96,128
  fleet 256 8,12,16,24,32,48,64,96,128,192,256
}

case ${1:?usage: run_simulator.sh short|long|bounds|fleet64|scaling|score|calibrate|validate} in
short)
  $FLEET moe30tp4 --instances 16 --workloads sharegpt --loads 50 --strategies $METHODS --ks 2,4,8,16 --seeds 0 ;;
long) bounds; fleet64; scaling; score ;;
score) score ;;
bounds) bounds ;;
fleet64) fleet64 ;;
scaling) scaling ;;
calibrate)
  for p in dsv4 moe28 moe30tp4; do for wl in sharegpt openr1 openswe; do
    t=$(tag_of $p $wl)
    if [ $p = moe30tp4 ]; then  # the paced runs at 30/50/80%: the RTX fleets upgrade with pacing
      $PY -m sim.calibrate "$p-$wl" results/*_sim-"$t"-"$wl"-{30,50,80}-*_0
    else
      $PY -m sim.calibrate "$p-$wl" results/*_sim-"$t"-"$wl"-*_0 results/*_sim-"$t"nogate-"$wl"-*_0
    fi
  done; done ;;
validate)
  for p in dsv4 moe28; do for wl in sharegpt openr1; do
    t=$(tag_of $p $wl)
    cal=$(ls -d results/*_sim-calibration-"$p"-"$wl" 2> /dev/null | tail -1)/calibration.json
    [ -f "$cal" ] || cal=recorded/simulator/calibrations/$p-$wl.json
    echo "$p $wl: $cal"
    for md in steady drain restart ckpt; do
      $PY -m sim.run --replay results/*_sim-"$t"-"$wl"-{30,50,80}-"$md"_0 --calibration "$cal"
    done
    if [ "$t" = dsv4r ]; then u=dsv4r; else u=${t}nogate; fi  # dsv4r's own Veer runs are unpaced
    $PY -m sim.run --replay results/*_sim-"$u"-"$wl"-{30,50,80}-shadow_0 --calibration "$cal"
  done; done ;;
*) echo "unknown step $1"; exit 1 ;;
esac
