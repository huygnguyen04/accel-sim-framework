#!/bin/bash
# Compile NAME.cu for sm_80, run it on the GPU, record an NVBit trace and pack it.
# Usage: ./trace.sh NAME        Output: NAME_traces.tar.gz
# Needs ACCEL_ROOT (the built accel-sim-framework); the container sets it.
# WORKLOADS is the folder that holds NAME.cu (default: the current folder).
set -euxo pipefail
NAME="$1"
export HOME="$PWD"
W="$PWD/$NAME"
SRC="${WORKLOADS:-.}/$NAME.cu"

# On failure, still return a tarball with the logs, so an HTCondor job finishes
# instead of going on hold, and show the tracer log in the job's .err file.
on_exit() {
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "trace.sh FAILED (exit $rc)" >&2
    [ -f "$W/trace_run.log" ] && tail -n 50 "$W/trace_run.log" >&2
    tar -czf "${NAME}_traces.tar.gz" "$NAME" 2>/dev/null || touch "${NAME}_traces.tar.gz"
  fi
}
trap on_exit EXIT
rm -rf "$W"
mkdir -p "$W/traces/traces"
cp "$SRC" "$W/"

nvidia-smi -L || true   # not always bound into the container

nvcc -O2 -gencode arch=compute_80,code=sm_80 "$W/$NAME.cu" -o "$W/$NAME"
"$W/$NAME" | tee "$W/hw_run.log"

CUDA_INJECTION64_PATH="$ACCEL_ROOT/util/tracer_nvbit/tracer_tool/tracer_tool.so" \
NVBIT_INSTRUMENTATION_ENABLED=1 USER_DEFINED_FOLDERS=1 TRACES_FOLDER="$W/traces" \
"$W/$NAME" > "$W/trace_run.log" 2>&1

"$ACCEL_ROOT/util/tracer_nvbit/tracer_tool/traces-processing/post-traces-processing" \
  "$W/traces/traces" -j "${OMP_NUM_THREADS:-4}"
cat "$W/traces/traces/kernelslist.g"

tar -czf "${NAME}_traces.tar.gz" "$NAME"
