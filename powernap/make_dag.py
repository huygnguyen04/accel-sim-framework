#!/usr/bin/env python3
"""Write the job list that reproduces the PowerNap results: trace each workload once, then
simulate it in six configurations.

  make_dag.py --staging /staging/groups/<group>/powernap > powernap.dag   (HTCondor DAGMan)
  make_dag.py --local > run_all.sh                                        (one Linux machine)

Configurations (every one except nogate also has AccelWattch's lane/register-file gating on):
  nogate   stock AccelWattch, no gating
  gate     stock AccelWattch lane and register-file gating; idle units cost nothing
  cbase    idle units pay their clock energy and are never gated: the ungated baseline
  cgate0   gate as soon as a unit is empty, free wake-up: the ideal (Vortex) gate
  cgate    gate after 1 idle cycle, with wake-up energy
  cgate16  gate after 16 idle cycles, with wake-up energy

The idle and wake-up energies come from ../results/gating_parameters.csv:
  --params final   measured on all six Vortex unit types (default)
  --params raw     the values our own runs used, where FP64, tensor and texture reused the FP32
                   ratio. summarize.py converts those runs to the final values.

Scaling from Vortex to the A100: Vortex gives E_idle/E_op for a unit that accepts one warp-op
per cycle. An A100 unit accepts one every II cycles (a100_issue_interval), so it does 1/II of a
warp-op per busy cycle, and its idle cost per cycle is (E_idle/E_op)/II. Wake-up energy scales
the same way. Wake-up latency is 0 cycles, as measured in Vortex.
"""
import argparse
import csv
import sys
from pathlib import Path

PARAMS = Path(__file__).resolve().parent.parent / "results" / "gating_parameters.csv"
WORKLOADS = ["vx_sgemm", "vx_softmax", "vx_bfs", "vx_hotspot", "vx_blackscholes", "vx_jacobi",
             "vx_mixfu", "vx_nw", "wmma_gemm", "attention", "vx_dgemm"]
# Peak use was about 20 GB for the two GEMMs and 8 GB for softmax; the rest fit in 8 GB.
MEM = {"vx_sgemm": "32GB", "vx_dgemm": "32GB", "vx_softmax": "12GB"}
INTERVAL = {"tiny": 10}   # cycles per power sample; 100 for everything else
LANE_GATING = "-gpgpu_clock_gated_lanes 1 -gpgpu_clock_gated_reg_file 1"


def configs(which):
    """{configuration: (lane gating on, extra simulator options)}"""
    suffix = "_raw_runs" if which == "raw" else ""
    rows = list(csv.DictReader(open(PARAMS)))
    frac = ",".join(f"{float(r['idle_clock_frac' + suffix]):.4f}" for r in rows)
    wake = ",".join(f"{float(r['wakeup_energy' + suffix]):.4f}" for r in rows)

    def opts(wake_energy, threshold, policy):
        return (f"-gpgpu_unit_idle_clock_frac {frac} -gpgpu_unit_gating_wakeup_energy {wake_energy} "
                f"-gpgpu_unit_gating_wakeup_latency 0,0,0,0,0,0 "
                f"-gpgpu_unit_gating_idle_threshold {threshold}" + (" -gpgpu_unit_gating_policy 1" if policy else ""))

    return {"nogate": (False, ""), "gate": (True, ""),
            "cbase": (True, opts(wake, 1, False)), "cgate0": (True, opts("0", 0, True)),
            "cgate": (True, opts(wake, 1, True)), "cgate16": (True, opts(wake, 16, True))}


def interval(a, workload):
    return a.interval or INTERVAL.get(workload, 100)


def write_dag(a, names, cfgs):
    s = f'STAGING="{a.staging}"'
    print("# PowerNap runs for HTCondor DAGMan, written by make_dag.py.")
    print("# Submit from this folder:  condor_submit_dag <this file>\n")
    for w in names:
        if w == "lammps" and not a.no_trace:
            print(f"JOB T_{w} lammps/lmp_trace.sub\nVARS T_{w} {s}")
            print(f"JOB P_{w} lammps/lmp_post.sub\nVARS P_{w} {s}")
            print(f"PARENT T_{w} CHILD P_{w}")
            parent = f"P_{w}"
        elif not a.no_trace:
            print(f'JOB T_{w} trace.sub\nVARS T_{w} {s} NAME="{w}"')
            parent = f"T_{w}"
        for c, (lanes, extra) in cfgs.items():
            v = [s, f'NAME="{w}"', f'TAG="{c}"']
            if lanes:
                v.append('GATING="1"')
            if w in MEM:
                v.append(f'MEM="{MEM[w]}"')
            if interval(a, w) != 100:
                v.append(f'INTERVAL="{interval(a, w)}"')
            if extra:
                v.append(f'EXTRA="{extra}"')
            print(f"JOB {c}_{w} sim.sub\nVARS {c}_{w} " + " ".join(v))
        if not a.no_trace:
            print(f"PARENT {parent} CHILD " + " ".join(f"{c}_{w}" for c in cfgs))
        print()


def write_local(a, names, cfgs):
    print("#!/bin/bash\n# PowerNap runs on one machine, written by make_dag.py --local.")
    print("# Needs ACCEL_ROOT, and an sm_8x NVIDIA GPU (such as an A100) for the trace steps.")
    print('set -euo pipefail\ncd "$(dirname "$0")"\nROOT=$PWD')
    print('export SCRIPTS="$ROOT/scripts" WORKLOADS="$ROOT/workloads"\nmkdir -p work && cd work\n')
    for w in names:
        if not a.no_trace:
            print(f'[ -s {w}_traces.tar.gz ] || bash "$ROOT/trace.sh" {w}')
        for c, (lanes, extra) in cfgs.items():
            flags = " ".join(x for x in (LANE_GATING if lanes else "", extra) if x)
            print(f'bash "$ROOT/sim.sh" {w} {c} {interval(a, w)} "{flags}"')
        print()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--staging", help="shared folder with containers/, traces/ and results/")
    out.add_argument("--local", action="store_true", help="write a shell script instead of a DAG")
    p.add_argument("--params", choices=["final", "raw"], default="final")
    p.add_argument("--only", help="comma-separated workloads, such as tiny or vx_bfs,attention "
                                  "(default: the 11 in the results)")
    p.add_argument("--no-trace", action="store_true", help="the traces already exist")
    p.add_argument("--cold", action="store_true", help="start with an empty L2: cudaMemcpy data is not "
                   "preloaded (runs are tagged cold-<configuration>; not part of the main results)")
    p.add_argument("--interval", type=int, help="cycles per power sample (default 100; 10 for tiny)")
    a = p.parse_args()

    names = a.only.split(",") if a.only else WORKLOADS
    here = Path(__file__).resolve().parent
    for n in names:
        if n == "lammps":
            if a.local and not a.no_trace:
                sys.exit("lammps tracing has its own jobs: see lammps/README.md")
        elif not (here / "workloads" / f"{n}.cu").exists():
            sys.exit(f"no workloads/{n}.cu")
    cfgs = configs(a.params)
    if a.cold:
        cfgs = {f"cold-{c}": (g, (x + " -gpgpu_perf_sim_memcpy 0").strip()) for c, (g, x) in cfgs.items()}
    (write_local if a.local else write_dag)(a, names, cfgs)
