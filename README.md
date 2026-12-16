# PowerNap: unit-level clock gating in Accel-Sim

This fork of [Accel-Sim](https://github.com/accel-sim/accel-sim-framework) estimates how much GPU power is spent clocking execution units that have nothing to do, and how much of it per-unit clock gating removes.

Across 11 GPU workloads and one LAMMPS time step on an A100 model, gating idle units removes **30-55% of simulated power (mean 43%)** compared with a design that has no unit gating. It adds no cycles.

**Team:** Sai Rajat Goparaju, Armaan Kanchan, Huy Gia Nguyen and Arthur Lin. This is our course project for CS/ECE 752 at UW-Madison.

**[Presentation slides](https://docs.google.com/presentation/d/1dAo-Fcp7hxSQUHD81FYyZSCoH6t7AJWEWPx5fAx0tVI/view)** | [Results data](results/) | [Reproduce the simulations](powernap/) | [Original Accel-Sim README](README.accel-sim.md)

## How it works

A GPU core (SM) has separate units for FP32, FP64, integer, special functions, tensor and texture work. Most kernels use only a few of them, but an idle unit still burns power if its clock keeps running.

1. **Measure the gate.** We measured the energy of a real per-unit clock gate in the open-source [Vortex](https://github.com/SaiRajat2303/vortex_cs752) GPU, at gate level in the ASAP7 process. An idle, clocked unit uses 17-60% of the energy of a real operation every cycle.
2. **Model it.** We added per-unit gate states and idle-clock energy to the simulator and its AccelWattch power model. Stock AccelWattch does not charge for idle units.
3. **Apply it to an A100.** We scaled the Vortex energy ratios to the A100's units and ran every workload with and without gating.
4. **Check it.** We profiled the same 11 kernels on a real A100 with Nsight Compute, to see whether the same units are idle.

The simulator changes are in a second fork, [huygnguyen04/gpgpu-sim_distribution](https://github.com/huygnguyen04/gpgpu-sim_distribution). The setup script here downloads it automatically. Its [UNIT_GATING.md](https://github.com/huygnguyen04/gpgpu-sim_distribution/blob/unit-clock-gating/UNIT_GATING.md) describes the model and every option.

## Results

<img src="results/figures/savings.png" alt="Power saved by unit clock gating for each workload, for the ideal gate and two less ideal gates" width="520">

Savings are relative to the ungated design. "Ideal gate" closes as soon as a unit is empty and wakes for free, which is how the Vortex gate behaves. The next two columns use a less ideal gate, with wake-up energy and a 1-cycle or 16-cycle wait before gating. "Lane gating" is the gating AccelWattch already had.

| Workload | Ungated (W) | Gated (W) | Ideal gate | 1-cycle wait | 16-cycle wait | Lane gating |
|---|---:|---:|---:|---:|---:|---:|
| `attention` | 263.3 | 125.1 | **52.5%** | 48.5% | 45.7% | 11.8% |
| `bfs` | 141.7 | 88.1 | **37.8%** | 37.6% | 37.4% | 2.1% |
| `blackscholes` | 333.5 | 220.3 | **33.9%** | 27.6% | 27.8% | 0.7% |
| `dgemm` | 321.7 | 177.9 | **44.7%** | 42.7% | 39.5% | 0.0% |
| `hotspot` | 411.2 | 289.4 | **29.6%** | 24.1% | 23.4% | 1.0% |
| `jacobi` | 235.4 | 106.2 | **54.9%** | 54.4% | 53.9% | 0.0% |
| `mixfu` | 360.9 | 251.7 | **30.3%** | 26.2% | 26.0% | 0.0% |
| `nw` | 108.7 | 64.2 | **40.9%** | 40.8% | 40.8% | 1.4% |
| `sgemm` | 355.2 | 215.6 | **39.3%** | 35.0% | 33.4% | 0.0% |
| `softmax` | 250.3 | 119.5 | **52.3%** | 51.7% | 50.7% | 0.0% |
| `wmma_gemm` | 269.1 | 128.1 | **52.4%** | 52.1% | 51.1% | 0.0% |
| LAMMPS (1 step) | 178.7 | 91.5 | **48.8%** | 47.8% | 47.2% | 1.7% |

Read the watts as relative. The power model uses GV100 values that are not calibrated for the A100.

### Where the saving comes from

Part of it comes from units a workload never uses, and the rest from short gaps in units it does use.

<img src="results/figures/breakdown.png" alt="Idle-clock power removed per workload, split into never-used units and idle gaps in used units" width="520">

The next figure shows how often the ideal gate keeps each unit off. "n/u" marks a unit the workload never uses, which is off the whole time.

<img src="results/figures/gated_heatmap.png" alt="Share of cycles each unit is clock-gated, per workload" width="520">

### Check against a real A100

Mostly the same units are idle on real hardware: texture is never used, FP64 is at most 24% busy, and the tensor unit at most 6%. The main exception is `mixfu`, which keeps the real special-function unit 25% busy while the simulator shows it idle. Using the measured activity instead of the simulated one changes the projected saving by less than 6% for 8 of the 11 workloads. The other three (`softmax`, `bfs`, `nw`) run on more SMs on the real GPU, so their projected saving is 13-56% higher.

<img src="results/figures/ncu_vs_sim.png" alt="Busy fraction of each unit on a real A100 compared with Accel-Sim" width="520">

All data tables and figures are in [results/](results/).

## Build

The requirements are the same as for Accel-Sim: Linux and CUDA (we used 12.4). See [Dependencies](README.accel-sim.md#dependencies).

```bash
git clone https://github.com/huygnguyen04/accel-sim-framework.git
cd accel-sim-framework
pip3 install -r requirements.txt
export CUDA_INSTALL_PATH=/usr/local/cuda
source ./gpu-simulator/setup_environment.sh
cmake -S ./gpu-simulator/ -B ./gpu-simulator/build
cmake --build ./gpu-simulator/build -j8
cmake --install ./gpu-simulator/build
```

If the setup script asks for a GPGPU-Sim repository and branch, press Enter twice to accept the defaults, which point to our fork.

## Run a gating experiment

You need a trace of your program. Collect one with the [tracer](README.accel-sim.md#tracer), or use the [pre-collected traces](README.accel-sim.md#pre-collected-traces). Then, from the repository root:

```bash
TRACE=/path/to/traces/kernelslist.g
CFG=$PWD/gpu-simulator
COMMON="-trace $TRACE
  -config $CFG/gpgpu-sim/configs/tested-cfgs/SM80_A100/gpgpusim.config
  -config $CFG/configs/tested-cfgs/SM80_A100/trace.config
  -power_simulation_enabled 1 -power_simulation_mode 0
  -accelwattch_xml_file $CFG/gpgpu-sim/configs/tested-cfgs/SM7_GV100/accelwattch_sass_sim.xml
  -gpgpu_clock_gated_lanes 1 -gpgpu_clock_gated_reg_file 1
  -gpgpu_unit_idle_clock_frac 0.2578,0.0851,0.0849,0.0656,0.0753,0.1387"

# Ungated baseline: idle units keep their clock
$CFG/bin/release/accel-sim.out $COMMON -gpgpu_unit_gating_policy 0 > ungated.log

# Ideal gate: closes as soon as the unit is empty, wakes in 0 cycles
$CFG/bin/release/accel-sim.out $COMMON -gpgpu_unit_gating_policy 1 \
  -gpgpu_unit_gating_idle_threshold 0 -gpgpu_unit_gating_wakeup_latency 0 > gated.log
```

The six values are the idle cost of the FP32, FP64, integer, special-function, tensor and texture units. They come from our Vortex measurements, listed in [gating_parameters.csv](results/gating_parameters.csv). Both runs need the same idle cost, or the comparison means nothing.

AccelWattch writes its power report to `accelwattch_power_report.log` in the folder you run from, so save or rename it between runs.

## Reproduce our results

[powernap/](powernap/) has the jobs behind the simulated results: the container, the 11 workloads, the tracing and simulation jobs, and the scripts that build the savings table and the figures. They run on an HTCondor cluster such as CHTC, or on one Linux machine. LAMMPS also needs an input file that we do not include.

## What the numbers do not show

- **This is not an extra saving on an A100.** The result is for a design without unit gating, such as the original Vortex. Our board-power measurements suggest a real A100 already gates most of its idle units.
- **The idle cost is transferred, not measured on the A100.** It comes from Vortex units. If the true cost is half of ours, the savings are 17-38%. If it is double, they are 46-71%.
- **Clock gating does not reduce leakage.** Leakage stays in the total power in every result.
- **The gate's own power is left out.** In Vortex it is a counter, a latch and an AND gate per unit.
- **LAMMPS is one regular time step.** The slower steps that rebuild the neighbor list are not simulated.

## Credits

- Accel-Sim, GPGPU-Sim and AccelWattch are the work of their authors. If you use this fork, please cite them as described in [How to Cite](README.accel-sim.md#how-to-cite). The upstream license applies.
- Sai Rajat Goparaju and Armaan Kanchan built the clock gate in the Vortex RTL, in [vortex_cs752](https://github.com/SaiRajat2303/vortex_cs752).
- Huy Gia Nguyen built the gating model in this fork, measured the gate's energy and ran the simulations.
- Arthur Lin set up LAMMPS and profiled it on a real GPU.
