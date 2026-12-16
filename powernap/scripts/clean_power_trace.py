#!/usr/bin/env python3
"""Clean AccelWattch per-sample power/metric traces into CSVs for idle analysis.

Inputs (from a run with -power_trace_enabled 1):
  gpgpusim_power_trace_report_*.log.gz   per-sample power per unit (W)
  gpgpusim_metric_trace_report_*.log.gz  per-sample access counts per unit

Outputs (in OUT_DIR):
  unit_power_timeline.csv   wide: one row per sample, one column per unit (W)
  unit_activity_long.csv    long: sample x unit with power, accesses, idle flag
  unit_idle_summary.csv     one row per unit: idle %, longest idle stretch, verdict

Cleaning applied:
  - power header has CONSTP and STATICP merged into "CONSTPSTATICP"; split it
  - drop the trailing empty column every data row carries
  - clip negative access counts to 0 (DC_RM goes negative: hits minus accesses
    computed per interval)
  - tag samples during each kernel's launch latency (no warps yet) as phase
    "launch" and leave them out of the idle statistics; each run of launch
    samples starts a new kernel, named from simulation.log
"""
import argparse
import csv
import glob
import gzip
import os

UNITS = [  # power column, readable name, metric columns that count its accesses
    ("IBP", "instruction buffer", ["TOT_INST"]),
    ("ICP", "instruction cache", ["IC_H", "IC_M"]),
    ("DCP", "L1 data cache", ["DC_RH", "DC_RM", "DC_WH", "DC_WM"]),
    ("TCP", "texture cache", ["TC_H", "TC_M"]),
    ("CCP", "constant cache", ["CC_H", "CC_M"]),
    ("SHRDP", "shared memory", ["SHRD_ACC"]),
    ("RFP", "register file", ["REG_RD", "REG_WR"]),
    ("INTP", "integer ALU", ["INT_ACC"]),
    ("FPUP", "FP32 ALU", ["FPU_ACC"]),
    ("DPUP", "FP64 ALU", ["DPU_ACC"]),
    ("INT_MUL24P", "int mul24", ["INT_MUL24_ACC"]),
    ("INT_MUL32P", "int mul32", ["INT_MUL32_ACC"]),
    ("INT_MULP", "int mul", ["INT_MUL_ACC"]),
    ("INT_DIVP", "int div", ["INT_DIV_ACC"]),
    ("FP_MULP", "FP mul", ["FP_MUL_ACC"]),
    ("FP_DIVP", "FP div (SFU)", ["FP_DIV_ACC"]),
    ("FP_SQRTP", "FP sqrt (SFU)", ["FP_SQRT_ACC"]),
    ("FP_LGP", "FP log (SFU)", ["FP_LG_ACC"]),
    ("FP_SINP", "FP sin (SFU)", ["FP_SIN_ACC"]),
    ("FP_EXP", "FP exp (SFU)", ["FP_EXP_ACC"]),
    ("DP_MULP", "FP64 mul", ["DP_MUL_ACC"]),
    ("DP_DIVP", "FP64 div", ["DP_DIV_ACC"]),
    ("TENSORP", "tensor core", ["TENSOR_ACC"]),
    ("TEXP", "texture unit", ["TEX_ACC"]),
    ("SCHEDP", "warp scheduler", ["TOT_INST"]),
    ("L2CP", "L2 cache", ["L2_RH", "L2_RM", "L2_WH", "L2_WM"]),
    ("MCP", "memory controller", ["MEM_RD", "MEM_WR", "MEM_PRE"]),
    ("NOCP", "interconnect", ["NOC_A"]),
    ("DRAMP", "DRAM", ["MEM_RD", "MEM_WR", "MEM_PRE"]),
    ("PIPEP", "pipeline regs", ["PIPE_A"]),
]
IDLE_COLS = ["IDLE_COREP", "CONSTP", "STATICP"]
# Known modeling artifacts to keep in mind when reading the verdicts.
NOTES = {
    "ICP": "0 accesses in trace-driven mode is a simulator artifact; real warps always "
           "fetch instructions - do not count as gateable",
    "MCP": "power is nonzero with 0 DRAM accesses (McPAT baseline); no real MC activity",
    "DRAMP": "0 because -gpgpu_perf_sim_memcpy 1 preloads inputs into L2",
    "DCP": "DC_RM read misses clipped from negative values",
}


def read_trace(pattern):
    path = sorted(glob.glob(pattern))[-1]
    with gzip.open(path, "rt") as f:
        rows = [line.rstrip("\n").split(",") for line in f if line.strip()]
    header = [h.strip() for h in rows[0] if h.strip()]
    if "CONSTPSTATICP" in header:
        i = header.index("CONSTPSTATICP")
        header[i:i + 1] = ["CONSTP", "STATICP"]
    data = []
    for r in rows[1:]:
        vals = [float(v) for v in r if v.strip() != ""]
        if len(vals) != len(header):
            raise SystemExit(f"{path}: row has {len(vals)} values, header {len(header)}")
        data.append(dict(zip(header, vals)))
    return path, data


def kernel_names(sim_dir):
    names = []
    with open(os.path.join(sim_dir, "simulation.log"), errors="replace") as f:
        for line in f:
            if line.startswith("kernel_name = "):
                n = line.split("=", 1)[1].strip()
                if not names or names[-1] != n:
                    names.append(n)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim_dir", nargs="?", default="sim-a100")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--interval", type=int, default=100,
                    help="cycles per sample (the -gpgpu_runtime_stat frequency)")
    ap.add_argument("--launch-latency", type=int, default=None,
                    help="-gpgpu_kernel_launch_latency (default: read gpgpusim.config)")
    args = ap.parse_args()
    if args.launch_latency is None:
        args.launch_latency = 0
        with open(os.path.join(args.sim_dir, "gpgpusim.config")) as f:
            for line in f:
                if line.startswith("-gpgpu_kernel_launch_latency"):
                    args.launch_latency = int(line.split()[1])
    out = args.out_dir or os.path.join(args.sim_dir, "power_csv")
    os.makedirs(out, exist_ok=True)

    ppath, power = read_trace(os.path.join(args.sim_dir, "gpgpusim_power_trace_report_*.log.gz"))
    mpath, metric = read_trace(os.path.join(args.sim_dir, "gpgpusim_metric_trace_report_*.log.gz"))
    assert len(power) == len(metric), "power and metric traces differ in length"

    clipped = 0
    for m in metric:
        for k, v in m.items():
            if v < 0:
                m[k] = 0.0
                clipped += 1

    # Launch-latency samples: no instructions, no static power, and no dynamic power
    # except the memory controller's constant floor. Each run of them starts a kernel.
    def is_launch(p, m):
        dyn = sum(p[u[0]] for u in UNITS if u[0] != "MCP")
        return m["TOT_INST"] == 0 and p["STATICP"] == 0 and dyn == 0

    names = kernel_names(args.sim_dir)
    rows, k, local, prev_launch = [], -1, 0, False
    for i, (p, m) in enumerate(zip(power, metric)):
        launch = is_launch(p, m)
        if i == 0 or (launch and not prev_launch):
            k, local = k + 1, 0
        prev_launch = launch
        rows.append({
            "sample": i + 1,
            "cycle_start": i * args.interval,
            "cycle_end": (i + 1) * args.interval,
            "kernel": names[k] if k < len(names) else f"kernel_{k + 1}",
            "kcycle": local * args.interval,
            "phase": "launch" if launch else "kernel",
            "p": p,
            "m": m,
        })
        local += 1

    # Anchor kernel-relative cycles to the end of the launch latency (warps start
    # issuing at exactly launch_latency), since a sample can straddle two kernels.
    for kname in dict.fromkeys(r["kernel"] for r in rows):
        seg = [r for r in rows if r["kernel"] == kname]
        first = next((j for j, r in enumerate(seg) if r["phase"] == "kernel"), len(seg))
        for j, r in enumerate(seg):
            r["kcycle"] = args.launch_latency + (j - first) * args.interval

    # Wide power timeline.
    with open(os.path.join(out, "unit_power_timeline.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample", "cycle_start", "cycle_end", "kernel", "kernel_cycle_start",
                    "phase", "total_W"]
                   + [u[0][:-1] if u[0].endswith("P") else u[0] for u in UNITS]
                   + ["dynamic_sum_W", "idle_core_W", "constant_W", "static_W",
                      "active_SMs"])
        for r in rows:
            p = r["p"]
            dyn = sum(p[u[0]] for u in UNITS)
            w.writerow([r["sample"], r["cycle_start"], r["cycle_end"], r["kernel"],
                        r["kcycle"], r["phase"], round(p["power"], 4)]
                       + [round(p[u[0]], 4) for u in UNITS]
                       + [round(dyn, 4), round(p["IDLE_COREP"], 4), round(p["CONSTP"], 4),
                          round(p["STATICP"], 4), round(108 - r["m"]["IDLE_CORE_N"], 1)])

    # Long format with an idle flag per unit per sample.
    # Idle = no accesses in the interval. Memory-side units (L2, MC, NOC) report a
    # small power floor even with zero accesses, so power alone is not used.
    def accesses(r, u):
        return sum(r["m"].get(c, 0.0) for c in u[2])

    with open(os.path.join(out, "unit_activity_long.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample", "cycle_start", "cycle_end", "kernel", "kernel_cycle_start",
                    "phase", "unit", "unit_name",
                    "power_W", "accesses", "idle"])
        for r in rows:
            for u in UNITS:
                a = accesses(r, u)
                w.writerow([r["sample"], r["cycle_start"], r["cycle_end"], r["kernel"],
                            r["kcycle"], r["phase"], u[0][:-1] if u[0].endswith("P") else u[0], u[1],
                            round(r["p"][u[0]], 4), round(a, 3), int(a == 0)])

    # Per-kernel, per-unit idle summary over the kernel phase only. Cycles are
    # relative to each kernel's start (launch latency included, as in gpu_sim_cycle).
    with open(os.path.join(out, "unit_idle_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel", "unit", "unit_name", "avg_power_W", "max_power_W",
                    "total_accesses", "active_samples", "idle_samples", "pct_idle",
                    "longest_idle_cycles", "num_idle_periods",
                    "first_active_cycle", "last_active_cycle", "verdict", "notes"])
        kernels = list(dict.fromkeys(r["kernel"] for r in rows))
        n_kern = 0
        for kname in kernels:
            kern = [r for r in rows if r["kernel"] == kname and r["phase"] == "kernel"]
            n_kern += len(kern)
            summary = []
            for u in UNITS:
                idle = [accesses(r, u) == 0 for r in kern]
                runs, cur = [], 0
                for flag in idle:
                    if flag:
                        cur += 1
                    elif cur:
                        runs.append(cur)
                        cur = 0
                if cur:
                    runs.append(cur)
                active = [r for r, flag in zip(kern, idle) if not flag]
                pct = 100.0 * sum(idle) / len(idle)
                if not active:
                    verdict = "never used - gate whole kernel"
                elif pct >= 50:
                    verdict = "mostly idle - gating candidate"
                elif runs and max(runs) * args.interval >= 1000:
                    verdict = "active with long idle gaps"
                else:
                    verdict = "busy"
                pw = [r["p"][u[0]] for r in kern]
                summary.append((pct, [
                    kname, u[0][:-1] if u[0].endswith("P") else u[0], u[1],
                    round(sum(pw) / len(pw), 4), round(max(pw), 4),
                    round(sum(accesses(r, u) for r in kern), 1),
                    len(active), sum(idle), round(pct, 1),
                    max(runs, default=0) * args.interval, len(runs),
                    active[0]["kcycle"] if active else "",
                    active[-1]["kcycle"] + args.interval if active else "",
                    verdict, NOTES.get(u[0], "")]))
            for _, row in sorted(summary, key=lambda s: -s[0]):
                w.writerow(row)

    print(f"power trace : {ppath}\nmetric trace: {mpath}")
    print(f"{len(rows)} samples x {args.interval} cycles; "
          f"{len(kernels)} kernel(s); {len(rows) - n_kern} launch-latency samples "
          f"excluded from summary; "
          f"{clipped} negative access counts clipped to 0")
    print(f"wrote {out}/unit_power_timeline.csv, unit_activity_long.csv, unit_idle_summary.csv")


if __name__ == "__main__":
    main()
