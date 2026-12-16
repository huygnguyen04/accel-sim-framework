# Reproducing the simulations

This folder has the jobs we ran on [CHTC](https://chtc.cs.wisc.edu/), UW-Madison's HTCondor cluster, to get the simulated [results](../results/). You can repeat them on CHTC or on one Linux machine.

Each workload is traced once on a real GPU, then simulated six times. The simulations need no GPU.

| File | Purpose |
|---|---|
| `powernap.def`, `build.sub` | Container with the simulator, the gating code and the tracer |
| `trace.sh`, `trace.sub` | Compile and trace one workload (GPU job) |
| `sim.sh`, `sim.sub` | Simulate one workload in one configuration (CPU job) |
| `make_dag.py` | Writes the full job list, with the gating options for each configuration |
| `summarize.py` | Turns finished runs into the savings table |
| `scripts/` | Power-report parsing and the figures |
| `workloads/` | The [CUDA programs](workloads/README.md) |
| `lammps/` | [LAMMPS tracing jobs](lammps/README.md); you must supply the LAMMPS input |

## What it takes

- **Trace:** a GPU with compute capability 8.0 to 8.9, such as an A100, L40 or L40S. 15 minutes or less for most workloads, 1.5 to 2.5 hours for `hotspot`, `sgemm` and `dgemm`.
- **Simulation:** one CPU core per run. Most runs take 20 minutes to 6 hours, `softmax` and `sgemm` up to 13 hours and `dgemm` up to 21 hours. `sgemm` and `dgemm` need about 20 GB of memory, `softmax` 8 GB and the rest 5 GB or less.
- **Disk:** about 5 GB for the 11 packed traces.

The full set is 11 traces and 66 simulations.

Two parts of the project did not run on CHTC and are not here: the Vortex gate-energy measurements and the profiling on a real A100. Their results are in [results/](../results/).

## On CHTC

**1. Get the code.** On the submit server, in your home folder:

```bash
git clone https://github.com/huygnguyen04/accel-sim-framework.git
cd accel-sim-framework/powernap
mkdir -p logs
```

**2. Choose a staging folder** for the container, traces and results:

```bash
export STAGING=/staging/groups/<your group>/powernap
mkdir -p "$STAGING"/{containers,traces,results}
```

**3. Build the container** in an interactive job:

```bash
condor_submit -i build.sub
```

Inside that job:

```bash
apptainer build powernap.sif powernap.def
mv powernap.sif /staging/groups/<your group>/powernap/containers/
exit
```

**4. Test with the small workload.** This takes a few minutes:

```bash
python3 make_dag.py --staging "$STAGING" --only tiny > tiny.dag
condor_submit_dag tiny.dag
```

When it is done, `logs/trace_tiny_*.out` should say `PASS`, and `python3 summarize.py "$STAGING/results"` should list `tiny`.

**5. Run everything:**

```bash
python3 make_dag.py --staging "$STAGING" > powernap.dag
condor_submit_dag powernap.dag
```

**6. Compare with our numbers:**

```bash
python3 summarize.py "$STAGING/results" -o gating_summary.csv --compare ../results/gating_summary.csv
```

## On one machine

You need Linux, CUDA 12.3 or newer, and a GPU from the list above.

First build the simulator as in the [main README](../README.md#build), then the tracer. From the repository root:

```bash
./util/tracer_nvbit/install_nvbit.sh
make -C ./util/tracer_nvbit
export ACCEL_ROOT=$PWD
```

Then run the jobs one after another. Start with `--only tiny`; the full set adds up to about 250 hours of simulation.

```bash
cd powernap
python3 make_dag.py --local --only tiny > run_all.sh
bash run_all.sh
python3 summarize.py work
```

If you have the traces but no GPU, put the `*_traces.tar.gz` files in `work/` and the script skips tracing.

## Configurations and parameters

The six configurations (`nogate`, `gate`, `cbase`, `cgate0`, `cgate`, `cgate16`) are described in [results/README.md](../results/README.md#configurations). `make_dag.py` reads the idle and wake-up energies from [gating_parameters.csv](../results/gating_parameters.csv), so you can test other values by editing that file.

**Our own runs used slightly different values.** We ran them before measuring the FP64, tensor and texture units, and converted the results afterwards. `make_dag.py --params raw` repeats those runs exactly, and `summarize.py` converts them the same way. The default, `--params final`, simulates the final values directly. Both should give the same table.

`make_dag.py --cold` repeats the runs with an empty L2 cache. These are not part of the published results.

## Differences from our original jobs

We cleaned up the job files for this repository:

- One container now holds both the simulator and the gating code. We used a container with the original simulator, for `nogate` and `gate`, and a separately compiled binary for the other four.
- The staging folder is a setting instead of a fixed path.
- We removed early experiments that the results do not use.

The simulator source, the workloads and the simulator options are the same. We checked that `make_dag.py --params raw` writes the same options as our original 66 runs, and that `summarize.py` gives the published table from our original output. **We have not rebuilt the container or rerun the jobs from this cleaned-up version.**

Versions: Accel-Sim `7ba54de` and GPGPU-Sim `4195dd4f` plus our changes, CUDA 12.4.1, NVBit 1.8, Ubuntu 22.04.

## Common problems

| Problem | Fix |
|---|---|
| A job stays idle | `condor_q -better-analyze <job id>` shows which requirement is not met |
| `no kernel image is available for execution` | The job ran on an H100 or H200, which cannot run sm_80 code. Keep `gpus_maximum_capability = 8.9` |
| `instrumentation function should not use more than 24 registers` | CUDA is older than 12.3 |
| All power values are 0 | The kernel is shorter than one power sample. Pass `--interval 10` to `make_dag.py` |
| A simulation failed | The last line of `simulation.log` in the `_csv.tar.gz` file must be `exit=0` |
