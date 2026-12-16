# PowerNap: unit-level clock gating in Accel-Sim

Idle execution units in a GPU still burn power when their clock keeps running. This fork of [Accel-Sim](https://github.com/accel-sim/accel-sim-framework) estimates how much, and how much of it per-unit clock gating removes.

**Result: gating idle units saves 30-55% of simulated GPU power (43% on average) with no added cycles**, across 11 workloads and one LAMMPS time step on an A100 model. The comparison is with a design that has no unit gating.

**Team:** Sai Rajat Goparaju, Armaan Kanchan, Huy Gia Nguyen and Arthur Lin. CS/ECE 752 course project, UW-Madison.

## Documentation

### **[Presentation Slides](https://docs.google.com/presentation/d/1dAo-Fcp7hxSQUHD81FYyZSCoH6t7AJWEWPx5fAx0tVI/view)** – Slide deck summarizing the project

### **[Results Data](results/)** – All data tables and figures

### **[Reproduce the Simulations](powernap/)** – Container, workloads and CHTC jobs

### **[Gating Model](https://github.com/huygnguyen04/gpgpu-sim_distribution/blob/unit-clock-gating/UNIT_GATING.md)** – Simulator changes and every option, in our GPGPU-Sim fork

### **[Original Accel-Sim README](README.accel-sim.md)** – Upstream documentation

## Savings

| Workload | Ungated (W) | Gated (W) | Saved (W) | Saved (%) |
|---|---:|---:|---:|---:|
| `jacobi` | 235 | 106 | 129 | **54.9%** |
| `attention` | 263 | 125 | 138 | **52.5%** |
| `wmma_gemm` | 269 | 128 | 141 | **52.4%** |
| `softmax` | 250 | 119 | 131 | **52.3%** |
| LAMMPS (1 step) | 179 | 92 | 87 | **48.8%** |
| `dgemm` | 322 | 178 | 144 | **44.7%** |
| `nw` | 109 | 64 | 45 | **40.9%** |
| `sgemm` | 355 | 216 | 140 | **39.3%** |
| `bfs` | 142 | 88 | 54 | **37.8%** |
| `blackscholes` | 333 | 220 | 113 | **33.9%** |
| `mixfu` | 361 | 252 | 109 | **30.3%** |
| `hotspot` | 411 | 289 | 122 | **29.6%** |
| **Average** | **269** | **156** | **113** | **43.1%** |

Watts are rounded, and only comparable with each other: the power model is not calibrated for the A100. The average percentage is the mean of the 12 savings.

The table is for the ideal gate, which closes as soon as a unit is empty and wakes for free, as the Vortex gate does. With wake-up energy added, the average saving is 40.7% for a 1-cycle wait before gating and 39.7% for a 16-cycle wait:

<img src="results/figures/savings.png" alt="Power saved by unit clock gating for each workload, for the ideal gate and two less ideal gates" width="480">

Some units are never used by a workload and stay off the whole time ("n/u" below). The rest of the saving comes from short gaps in the units it does use.

<img src="results/figures/gated_heatmap.png" alt="Share of cycles each unit is clock-gated, per workload" width="480">

## How it works

1. **Measure the gate.** We measured a real per-unit clock gate in the open-source [Vortex](https://github.com/SaiRajat2303/vortex_cs752) GPU, at gate level in ASAP7. Each cycle, an idle unit with its clock on uses 17-60% of the energy of a real operation.
2. **Model it.** We added gate states and idle-clock energy for each unit to GPGPU-Sim and AccelWattch, which did not charge for idle units.
3. **Apply it to an A100.** We scaled the Vortex ratios to the A100's units and ran each workload with and without gating.
4. **Check it.** We profiled the 11 workloads on a real A100. Mostly the same units are idle, and using the measured activity changes the projected saving by less than 6% for 8 of the 11 (the other three save more). See the [comparison graph](results/figures/ncu_vs_sim.png).

## Build

You need Linux and CUDA (we used 12.4). See [Dependencies](README.accel-sim.md#dependencies).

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

The setup script downloads our GPGPU-Sim fork. If it asks for a repository and branch, press Enter twice.

## Run

To repeat our experiments, follow [powernap/](powernap/). To try gating on your own program, [collect a trace](README.accel-sim.md#tracer), then run this from the repository root:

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
mv accelwattch_power_report.log ungated_power.log

# Ideal gate: closes as soon as the unit is empty, wakes in 0 cycles
$CFG/bin/release/accel-sim.out $COMMON -gpgpu_unit_gating_policy 1 \
  -gpgpu_unit_gating_idle_threshold 0 -gpgpu_unit_gating_wakeup_latency 0 > gated.log
mv accelwattch_power_report.log gated_power.log
```

The six numbers are the idle cost of the FP32, FP64, integer, special-function, tensor and texture units, from [gating_parameters.csv](results/gating_parameters.csv). Use the same values in both runs.

## Limits

- **Not an extra saving on an A100.** The baseline has no unit gating, like the original Vortex. Our board-power measurements suggest a real A100 already gates most of its idle units.
- **The idle cost comes from Vortex, not from an A100.** At half our cost the savings are 17-38%, and at double they are 46-71%.
- **Leakage stays.** Clock gating does not reduce it, and every total includes it.
- **The gate's own power is left out.** In Vortex it is a counter, a latch and an AND gate per unit.
- **LAMMPS is one regular time step,** without the slower steps that rebuild the neighbor list.

## Credits

- **Sai Rajat Goparaju and Armaan Kanchan:** clock gate in the Vortex RTL ([vortex_cs752](https://github.com/SaiRajat2303/vortex_cs752))
- **Huy Gia Nguyen:** gating model in this fork, gate energy measurements, simulations
- **Arthur Lin:** LAMMPS setup and profiling on a real GPU

Accel-Sim, GPGPU-Sim and AccelWattch belong to their authors. Please [cite them](README.accel-sim.md#how-to-cite) if you use this fork. The upstream license applies.
