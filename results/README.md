# Results

Data behind the numbers in the [main README](../README.md). Percentages run from 0 to 100, and simulated watts are relative (GV100 power values, not calibrated for the A100).

## Configurations

Every workload ran on one trace under six configurations. All take exactly the same number of cycles.

| Name | Meaning |
|---|---|
| `nogate` | stock AccelWattch, no gating |
| `gate` | stock AccelWattch lane and register-file gating; idle units cost nothing |
| `cbase` | idle units pay their clock energy and are never gated: the **ungated baseline** |
| `cgate0` | unit gating with threshold 0 and no wake-up energy: the **ideal (Vortex) gate** |
| `cgate` | unit gating after 1 idle cycle, with wake-up energy |
| `cgate16` | unit gating after 16 idle cycles, with wake-up energy |

Every configuration except `nogate` also has lane and register-file gating on. Wake-up takes 0 cycles in all of them.

The main result is `1 - cgate0 / cbase`.

## Simulation files

| File | Contents |
|---|---|
| `gating_summary.csv` | **Final numbers.** Power per configuration, savings, share of cycles each unit is gated, number of wake-ups |
| `gating_parameters.csv` | Vortex energy measurements and the A100 idle and wake-up costs derived from them |
| `simulated_runs_raw.csv` | Direct simulator output: power and unit-cycle counts for each run |
| `idle_cost_sensitivity.csv` | Savings if the idle cost is half or double ours |
| `lammps_kernel_mix.csv` | Share of one LAMMPS step per kernel group, simulated and on a real L40S |

### Why the raw and final numbers differ

We ran the simulations before we had measured the FP64, tensor and texture units in Vortex, so those three used the FP32 ratio. The final numbers use the measured ratios. They are rescaled from the raw runs rather than simulated again, which is possible because the idle charge is linear and does not affect timing. The ideal-gate savings move by less than one percentage point. The largest change in any column is 1.5 points (`dgemm`, `cgate16`).

`gating_parameters.csv` lists both sets. The `_raw_runs` columns are the values the raw runs used. For each unit type and workload:

```
k     = (cbase_W - cgate0_W) / (raw idle_clock_frac * cbase (idle_on + waking))
new_W = raw_W + k * ((new - raw idle_clock_frac) * (idle_on + waking)
                     + (new - raw wakeup_energy) * wakeups)
```

The wake-up term applies only to `cgate` and `cgate16`. Summing the changes over the six units gives the final power. [summarize.py](../powernap/summarize.py) does this conversion.

### Units

`SP` is FP32, `DP` is FP64, `INT` is integer, `SFU` is special functions (square root, exponential and so on), `TENSOR` is the tensor core and `TEX` is texture.

In `simulated_runs_raw.csv`, `busy`, `idle_on`, `gated` and `waking` are cycles summed over all units of that type while their SM is active. They are blank for `nogate` and `gate`, which ran on the unmodified simulator.

## Real A100 files

These are in `real_a100/`. They cover the 11 kernels, not LAMMPS.

| File | Contents |
|---|---|
| `busy_vs_sim.csv` | Busy share of each unit, Nsight Compute on an A100-PCIE-40GB against the simulator |
| `projected_saving.csv` | Power the gate would remove, from simulated and from measured activity |
| `profile_summary.csv` | Instruction mix (%), active SMs, occupancy, L2 hit rate, DRAM traffic and GPU time |
| `board_power.csv` | Measured board power against simulated power |
| `idle_clock_power.csv` | Board power with idle and busy units on an A100-SXM4-80GB, and energy per instruction |

Integer and FP32 activity differ between the two sides in a consistent way. The A100 runs integer multiply-add on its FP32 pipe, while the simulator counts it as integer.

## Figures

These are in `figures/`. [make_figures.py](../powernap/scripts/make_figures.py) draws them from the CSV files above.

| File | Shows |
|---|---|
| `savings.png` | Saving per workload for the three gates |
| `breakdown.png` | Saving split into never-used units and idle gaps in used units |
| `gated_heatmap.png` | Share of cycles each unit is gated |
| `ncu_vs_sim.png` | Busy share per unit, real A100 against the simulator |
| `board_power.png` | Real board power against simulated power |
| `lammps_mix.png` | LAMMPS kernel mix, simulated and real |
