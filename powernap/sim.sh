#!/bin/bash
# Simulate one traced workload on the A100 model with AccelWattch, then write the CSVs.
# Usage: ./sim.sh NAME TAG [SAMPLE_CYCLES] ["EXTRA ACCEL-SIM OPTIONS"]
# Input:  NAME_traces.tar.gz in the current folder (from trace.sh)
# Output: NAME_TAG_csv.tar.gz (CSVs and simulation.log), NAME_TAG_full.tar.gz (all logs)
# Needs ACCEL_ROOT (the built accel-sim-framework); the container sets it.
# SCRIPTS is the folder with the Python scripts (default: ./scripts).
set -uo pipefail
NAME="$1"; TAG="$2"; INTERVAL="${3:-100}"
EXTRA=$(echo ${4:-})   # unquoted on purpose: trims the blanks sim.sub leaves
echo "Extra accel-sim options: ${EXTRA:-none}"
export HOME="$PWD"
RUN="${NAME}_${TAG}"
P=$(cd "${SCRIPTS:-scripts}" && pwd) || exit 1

tar -xzf "${NAME}_traces.tar.gz" || exit 1
W="$PWD/$NAME"
S="$W/sim-a100"
rm -rf "$S"; mkdir -p "$S"
CFG="$ACCEL_ROOT/gpu-simulator"
cp "$CFG/gpgpu-sim/configs/tested-cfgs/SM80_A100/gpgpusim.config" "$S/"
cp "$CFG/configs/tested-cfgs/SM80_A100/trace.config" "$S/"
# GV100 power coefficients: AccelWattch has no A100 ones
cp "$CFG/gpgpu-sim/configs/tested-cfgs/SM7_GV100/accelwattch_sass_sim.xml" "$S/accelwattch_gv100_uncalibrated.xml"

cd "$S"
"$CFG/bin/release/accel-sim.out" \
  -trace ../traces/traces/kernelslist.g \
  -config ./gpgpusim.config -config ./trace.config \
  -power_simulation_enabled 1 -power_simulation_mode 0 \
  -accelwattch_xml_file ./accelwattch_gv100_uncalibrated.xml \
  -aggregate_power_stats 0 -power_trace_enabled 1 \
  -gpgpu_runtime_stat "$INTERVAL:0" $EXTRA > simulation.log 2>&1
rc=$?
echo "exit=$rc" >> simulation.log

mkdir -p "$S/power_csv"
if [ "$rc" -eq 0 ]; then
  python3 "$P/export_kernel_power.py" accelwattch_power_report.log power_csv/kernel_power.csv
  python3 "$P/power_breakdown.py" accelwattch_power_report.log > power_csv/power_breakdown_a100.txt
  python3 "$P/clean_power_trace.py" . --interval "$INTERVAL"
fi
cp simulation.log power_csv/

cd "$(dirname "$W")"
tar -czf "${RUN}_csv.tar.gz" -C "$S" power_csv
# everything except the traces, which can be reused or made again
tar -czf "${RUN}_full.tar.gz" --exclude="$NAME/traces" "$NAME"
exit "$rc"
