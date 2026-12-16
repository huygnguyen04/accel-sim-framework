#!/usr/bin/env python3
"""Per-kernel AccelWattch breakdown: dynamic power per unit (gpu_avg_*P) next to
access counts (gpu_avg_*_ACC), flagging units that were never used (gating candidates)."""
import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "sim-a100/accelwattch_power_report.log"
text = open(path).read()

for block in re.split(r"(?=^kernel_name = )", text, flags=re.M):
    m = re.match(r"kernel_name = (\S+)", block)
    if not m:
        continue
    # Only the average section; the report also has min/max sections.
    avg = block.split("Kernel Maximum Power Data")[0]
    fields = dict(re.findall(r"^gpu_avg_(\w+?),? = ([-\d.e+]+)", avg, flags=re.M))
    total = float(re.search(r"kernel_avg_power = ([\d.]+)", avg).group(1))
    print(f"\n=== {m.group(1)}  kernel_avg_power = {total:.2f} W ===")

    power = {k[:-1]: float(v) for k, v in fields.items() if k.endswith("P")}
    idle_keys = ("IDLE_CORE", "CONST", "STATIC")
    dyn = {k: v for k, v in power.items() if k not in idle_keys}
    print(f"{'unit':<12}{'power (W)':>11}{'% of total':>12}")
    for k, v in sorted(dyn.items(), key=lambda kv: -kv[1]):
        if v > 0:
            print(f"{k:<12}{v:>11.3f}{100 * v / total:>11.1f}%")
    print(f"{'dynamic sum':<12}{sum(dyn.values()):>11.3f}{100 * sum(dyn.values()) / total:>11.1f}%")
    for k in idle_keys:
        print(f"{k:<12}{power.get(k, 0):>11.3f}{100 * power.get(k, 0) / total:>11.1f}%")

    unused = sorted(k for k, v in dyn.items() if v == 0)
    print("zero-power units (gating candidates):", ", ".join(unused))

    acc = {k[:-4]: float(v) for k, v in fields.items() if k.endswith("_ACC")}
    print("access counts (nonzero):",
          ", ".join(f"{k}={v:.1f}" for k, v in sorted(acc.items()) if v > 0))
    for k in ("TOT_INST", "FP_INT", "IDLE_CORE_N", "NUM_CORES"):
        if k in fields:
            print(f"{k} = {fields[k]}")
