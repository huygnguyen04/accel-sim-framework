# LAMMPS trace

These are the jobs we used to trace one LAMMPS time step. **They do not run as they are.** You need two things that are not in this repository:

- **A LAMMPS input.** Ours is a molecular system from a teammate's research. Put your own in `input/in.lmp` and `input/system.data`. The job passes three variables to the input: `infile` (the data file), `r` (the number of steps) and `NAME` (a label).
- **A LAMMPS container** with the Kokkos CUDA build, saved as `containers/lammps.sif` in your staging folder. If the binary is not `/opt/bamboo/lmp`, change `LMP_BIN` in `lmp_trace.sh`.

## Steps

1. Copy the tracing tools out of `powernap.sif`. Run this from the `powernap` folder on a machine with Apptainer. The jobs expect the result in `lammps/bin/` of the folder you submit from:

   ```bash
   mkdir -p lammps/bin
   apptainer exec powernap.sif bash -c '
     cp $ACCEL_ROOT/util/tracer_nvbit/tracer_tool/tracer_tool.so lammps/bin/
     cp /usr/local/cuda/bin/nvdisasm /usr/local/cuda/bin/cuobjdump "$(command -v xz)" lammps/bin/
     gcc -shared -fPIC -O2 -o lammps/bin/sysshim.so lammps/sysshim.c -ldl'
   ```

2. Choose which kernel launches to trace. `RANGE` in `lmp_trace.sub` must cover at least one complete time step. Ours, `3480-3700`, fits our input only. Find yours with an `nsys` timeline: each step starts at `FixNVEKokkosInitialIntegrateFunctor`.

3. Submit the trace, the post-processing and the six simulations:

   ```bash
   python3 make_dag.py --staging "$STAGING" --only lammps > lammps.dag
   condor_submit_dag lammps.dag
   ```

## What the jobs do

`select_lmp_window.py` cuts the trace to one regular time step. Steps that rebuild the neighbor list are about 11 times longer, which is too much to simulate. The script also relabels the trace from sm_89 to sm_86, because Accel-Sim has no opcode table for sm_89.

`sysshim.c` works around NVBit failing to find its tools inside an MPI program.
