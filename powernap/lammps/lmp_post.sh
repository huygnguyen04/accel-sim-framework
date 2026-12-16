#!/bin/bash
# CPU job inside powernap.sif: cut the raw LAMMPS trace to one complete MD step
# (select_lmp_window.py; STEPCAP steps, default 1), relabel sm_89 -> 86, run Accel-Sim's
# post-processing, and pack lammps_traces.tar.gz in the layout sim.sh expects.
set -euxo pipefail
export HOME="$PWD"
tar -xf lammps_raw.tar
T=lammps/traces/traces
tail -n 5 lammps/trace_run.log
python3 select_lmp_window.py "$T" --steps "${STEPCAP:-1}" | tee lammps/window.txt
"$ACCEL_ROOT/util/tracer_nvbit/tracer_tool/traces-processing/post-traces-processing" "$T" -j "$(nproc)"
head -n 5 "$T/kernelslist.g"; grep -c tracez "$T/kernelslist.g"
rm -f "$T"/*.trace.xz        # sim only reads the .tracez files
du -sh lammps
tar -czf lammps_traces.tar.gz lammps
