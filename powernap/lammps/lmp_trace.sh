#!/bin/bash
# GPU job inside the LAMMPS container: run the input once untraced (real-GPU timing), then
# again with the Accel-Sim NVBit tracer, tracing only kernel launches RANGE.
# Usage: ./lmp_trace.sh STEPS RANGE      Output: lammps_raw.tar (raw .trace.xz files)
# LMP is the LAMMPS binary inside the container.
set -uxo pipefail
STEPS="$1"; RANGE="$2"
LMP_BIN="${LMP:-/opt/bamboo/lmp}"
export HOME="$PWD"
W="$PWD/lammps"
mkdir -p "$W/traces/traces" RESULTS_
on_exit() { tar -cf lammps_raw.tar lammps 2>/dev/null || touch lammps_raw.tar; }
trap on_exit EXIT
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv || true
cp in.lmp system.data "$W/"

RUN="$LMP_BIN -k on g 1 -sf kk -pk kokkos neigh half -var infile system.data -var r $STEPS -in in.lmp"

# 1) real GPU, no tracer
( time $RUN -var NAME hw -log "$W/hw_lammps.log" ) > "$W/hw_run.log" 2>&1
echo "hw exit=$?" >> "$W/hw_run.log"
tail -n 40 "$W/hw_run.log"

# 2) traced run; kernel IDs count every launch, traced or not.
# NVBit needs nvdisasm and cuobjdump, and the tracer pipes each trace into xz. The LAMMPS
# container has none of them, so they are copied from powernap.sif (see README.md).
chmod +x nvdisasm cuobjdump xz
export PATH="$PWD:$PATH"
unset -f which 2>/dev/null || true
unset BASH_FUNC_which%% 2>/dev/null || true
# sysshim.so: NVBit's system("which nvdisasm") fails inside lmp, because MPI threads reap
# the child process. The shim answers "which" itself and logs [sysshim] lines.
LD_PRELOAD="$PWD/sysshim.so" \
CUDA_INJECTION64_PATH="$PWD/tracer_tool.so" NVBIT_INSTRUMENTATION_ENABLED=1 \
USER_DEFINED_FOLDERS=1 TRACES_FOLDER="$W/traces" DYNAMIC_KERNEL_RANGE="$RANGE" \
  $RUN -var NAME trace -log "$W/trace_lammps.log" > "$W/trace_run.log" 2>&1
rc=$?
echo "trace exit=$rc" >> "$W/trace_run.log"
tail -n 30 "$W/trace_run.log"
du -sh "$W/traces"
# fail the node (stops the DAG) unless the traced run worked and wrote kernels
n=$(ls "$W/traces/traces" | grep -c '^kernel-' || true)
if [ "$rc" -ne 0 ] || [ "$n" -eq 0 ]; then echo "TRACE FAILED (exit $rc, $n kernel files)" >&2; exit 1; fi
