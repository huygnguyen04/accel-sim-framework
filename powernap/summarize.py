#!/usr/bin/env python3
"""Turn finished runs into the savings table, in the format of ../results/gating_summary.csv.

usage: summarize.py <results folder> [-o summary.csv] [--compare ../results/gating_summary.csv]

The results folder holds <NAME>_<configuration>_csv.tar.gz files (from sim.sh), or folders
<workload>/<configuration>/ with kernel_power.csv and simulation.log. A workload needs all six
configurations: nogate, gate, cbase, cgate0, cgate, cgate16.

Runs made with `make_dag.py --params raw` are converted to the final gating parameters. This is
exact up to the printed precision, because the simulator adds
    idle_clock_frac * (idle_on + waking) + wakeup_energy * wakeups
to a unit's access counter, AccelWattch's power is linear in that counter, and the charge does
not affect timing. The watts per unit of charge follow from cbase and cgate0, which differ only
in this charge.
"""
import argparse
import csv
import re
import tarfile
from pathlib import Path

PARAMS = Path(__file__).resolve().parent.parent / "results" / "gating_parameters.csv"
CONFIGS = ["nogate", "gate", "cbase", "cgate0", "cgate", "cgate16"]
TYPES = ["SP", "DP", "INT", "SFU", "TENSOR", "TEX"]
# AccelWattch's name for each unit type in the power report
KEY = {"SP": "FPU", "DP": "DPU", "INT": "INT", "SFU": "FP_EX", "TENSOR": "TENSOR", "TEX": "TEX"}
PAYS_WAKEUP = {"cbase": False, "cgate0": False, "cgate": True, "cgate16": True}
TARBALL = re.compile(r"(.+)_((?:cold-)?)(nogate|gate|cbase|cgate0|cgate16|cgate)_csv\.tar\.gz$")
UNIT_LINE = re.compile(r"^unit_gating\[(\w+)\] busy = (\d+) idle_on = (\d+) gated = (\d+) "
                       r"waking = (\d+) wakeups = (\d+) wake_stall = (\d+)", re.M)


def parse_run(power_csv, log):
    """Cycle-weighted average power per unit, and the end-of-run gating counters."""
    if "exit=0" not in log.splitlines()[-1]:
        raise ValueError("the simulation did not finish with exit=0")
    rows = list(csv.DictReader(power_csv.splitlines()))
    cycles = [int(c) for c in re.findall(r"^gpu_sim_cycle = (\d+)", log, re.M)]
    if len(cycles) != len(rows):
        raise ValueError(f"{len(rows)} kernels but {len(cycles)} cycle counts")
    total = sum(cycles)

    def avg(column):
        return sum(float(r[column]) * c for r, c in zip(rows, cycles)) / total

    frac = re.search(r"^-gpgpu_unit_idle_clock_frac\s+(\S+)", log, re.M)
    return {"kernels": len(rows), "cycles": total, "power": avg("kernel_avg_power"),
            "units": {t: avg(f"gpu_avg_{KEY[t]}P") for t in TYPES},
            # the counters are cumulative, so the last line per type is the whole run
            "stats": {m[1]: [int(x) for x in m.groups()[1:]] for m in UNIT_LINE.finditer(log)},
            "frac": frac[1] if frac else "0"}


def find_runs(root):
    """{workload: {configuration: run}}"""
    runs = {}
    for f in sorted(root.glob("*_csv.tar.gz")):
        m = TARBALL.match(f.name)
        if not m:
            continue
        with tarfile.open(f) as t:
            text = {Path(x.name).name: t.extractfile(x).read().decode(errors="replace")
                    for x in t if Path(x.name).name in ("kernel_power.csv", "simulation.log")}
        add(runs, m[1] + ("_cold" if m[2] else ""), m[3], f, text)
    for d in sorted(root.glob("*/*/")):
        if d.name in CONFIGS and (d / "simulation.log").exists():
            text = {n: (d / n).read_text(errors="replace")
                    for n in ("kernel_power.csv", "simulation.log") if (d / n).exists()}
            add(runs, d.parent.name, d.name, d, text)
    return runs


def add(runs, name, config, where, text):
    try:
        run = parse_run(text["kernel_power.csv"], text["simulation.log"])
    except (KeyError, ValueError) as e:
        print(f"skipped {where}: {e}")
        return
    runs.setdefault(name.removeprefix("vx_"), {})[config] = run


def to_final(r, p):
    """Convert one workload's runs from the raw to the final gating parameters, in place."""
    for t in TYPES:
        old_f, new_f = p[t]["idle_clock_frac_raw_runs"], p[t]["idle_clock_frac"]
        old_w, new_w = p[t]["wakeup_energy_raw_runs"], p[t]["wakeup_energy"]
        _, idle, _, waking, _, _ = r["cbase"]["stats"][t]
        if not idle + waking:
            continue
        k = (r["cbase"]["units"][t] - r["cgate0"]["units"][t]) / (old_f * (idle + waking))
        for c, pays in PAYS_WAKEUP.items():
            _, idle, _, waking, wakeups, _ = r[c]["stats"][t]
            d = k * ((new_f - old_f) * (idle + waking) + pays * (new_w - old_w) * wakeups)
            r[c]["units"][t] += d
            r[c]["power"] += d


def summarize(name, r, p):
    used = [float(x) for x in r["cbase"]["frac"].split(",")]
    raw = [p[t]["idle_clock_frac_raw_runs"] for t in TYPES]
    final = [p[t]["idle_clock_frac"] for t in TYPES]
    if used == raw:
        to_final(r, p)
    elif used != final:
        print(f"note: {name} used idle costs {used}, not the published ones")
    if len({x["cycles"] for x in r.values()}) != 1:
        print(f"note: {name}: the configurations took different numbers of cycles")
    s = {"workload": name, **{f"{c}_W": r[c]["power"] for c in CONFIGS},
         "cycles": r["cbase"]["cycles"], "kernels": r["cbase"]["kernels"],
         "lane_save_pct": 100 * (1 - r["gate"]["power"] / r["nogate"]["power"])}
    for c in ("cgate0", "cgate", "cgate16"):
        s[f"{c}_save_pct"] = 100 * (1 - r[c]["power"] / r["cbase"]["power"])
    never = idle_gaps = 0.0
    for t in TYPES:
        busy, idle, gated, waking, wakeups, stall = r["cgate0"]["stats"][t]
        total = busy + idle + gated + waking
        s[f"{t}_gated_pct"] = 100 * gated / total if total else 0
        s[f"{t}_used"], s[f"{t}_wakeups"], s[f"{t}_stall"] = int(busy > 0), wakeups, stall
        removed = r["cbase"]["units"][t] - r["gate"]["units"][t]
        never, idle_gaps = (never + removed, idle_gaps) if busy == 0 else (never, idle_gaps + removed)
    s["removed_never_W"], s["removed_used_W"] = never, idle_gaps
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("-o", "--out", type=Path, help="write the table as CSV")
    ap.add_argument("--compare", type=Path, help="published gating_summary.csv to compare with")
    a = ap.parse_args()

    params = {r["unit"]: {k: float(v) for k, v in r.items() if k not in ("unit", "vortex_source")}
              for r in csv.DictReader(open(PARAMS))}
    table = []
    for name, r in sorted(find_runs(a.results).items()):
        missing = [c for c in CONFIGS if c not in r]
        if missing:
            print(f"skipped {name}: no finished run for {', '.join(missing)}")
            continue
        table.append(summarize(name, r, params))
    if not table:
        raise SystemExit(f"no complete set of runs in {a.results}")

    old = {r["workload"]: r for r in csv.DictReader(open(a.compare))} if a.compare else {}
    print(f"{'workload':<14}{'ungated W':>10}{'gated W':>9}{'ideal':>8}{'1-cycle':>9}{'16-cycle':>10}"
          + ("   published ideal" if old else ""))
    for s in table:
        line = (f"{s['workload']:<14}{s['cbase_W']:>10.1f}{s['cgate0_W']:>9.1f}{s['cgate0_save_pct']:>7.1f}%"
                f"{s['cgate_save_pct']:>8.1f}%{s['cgate16_save_pct']:>9.1f}%")
        if s["workload"] in old:
            line += f"{float(old[s['workload']]['cgate0_save_pct']):>17.1f}%"
        print(line)
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()} for s in table)
        print(f"wrote {a.out}")
