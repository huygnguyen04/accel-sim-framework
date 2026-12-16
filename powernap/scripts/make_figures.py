#!/usr/bin/env python3
"""Draw the figures in ../results/figures from the CSV files in ../results.

usage: make_figures.py [results folder] [output folder]     (needs matplotlib)
"""
import csv, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "results"
OUTF = Path(sys.argv[2]) if len(sys.argv) > 2 else RES / "figures"


def read(name):
    return list(csv.DictReader(open(RES / name)))


# reference palette (light mode), validated: blue, orange, aqua
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# Every figure is drawn at exactly the IEEE column width (3.5 in) with constrained layout and
# no tight-bbox cropping, so the font sizes below are the printed sizes.
COL_W = 3.5
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.constrained_layout.use": True,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
VAL = 7  # value labels on bars and heatmap cells

TYPES = ["SP", "DP", "INT", "SFU", "TENSOR", "TEX"]


def save(fig, name):
    fig.savefig(OUTF / f"{name}.png", dpi=300)


def label(w):
    return "LAMMPS (1 step)" if w == "lammps" else w


def style(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.5)


# ---------------------------------------------------------------- data
rows = [{k: v if k == "workload" else float(v) for k, v in r.items()} for r in read("gating_summary.csv")]
OUTF.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- fig: savings
order = sorted(rows, key=lambda r: r["cgate0_save_pct"])
fig, ax = plt.subplots(figsize=(COL_W, 4.0))
h = 0.26
ys = range(len(order))
series = [("cgate0_save_pct", "Ideal Vortex gate (cgate0)", BLUE),
          ("cgate_save_pct", "+ 1-cycle threshold, wake energy (cgate)", ORANGE),
          ("cgate16_save_pct", "+ 16-cycle threshold (cgate16)", AQUA)]
for i, (k, name, c) in enumerate(series):
    ax.barh([y + (1 - i) * h for y in ys], [r[k] for r in order], height=h * 0.86, color=c,
            label=name, edgecolor="white", linewidth=0.4)
for y, r in zip(ys, order):
    ax.text(r["cgate0_save_pct"] + 0.8, y + h, f"{r['cgate0_save_pct']:.1f}%", va="center",
            fontsize=VAL, color=INK)
ax.set_yticks(list(ys))
ax.set_yticklabels([label(r["workload"]) for r in order])
ax.set_xlabel("Power saved vs. ungated baseline (cbase), %")
ax.set_xlim(0, 65)
style(ax)
ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=1, frameon=False, handlelength=1.2)
save(fig, "savings")
plt.close(fig)

# ---------------------------------------------------------------- fig: where the saving comes from
order = sorted(rows, key=lambda r: r["removed_never_W"] + r["removed_used_W"])
fig, ax = plt.subplots(figsize=(COL_W, 3.5))
ys = list(range(len(order)))
nv = [r["removed_never_W"] for r in order]
us = [r["removed_used_W"] for r in order]
ax.barh(ys, nv, height=0.62, color=BLUE, label="Units never used by the workload", edgecolor="white", linewidth=0.6)
ax.barh(ys, us, left=nv, height=0.62, color=ORANGE, label="Used units, idle gaps between ops", edgecolor="white", linewidth=0.6)
for y, a, b in zip(ys, nv, us):
    ax.text(a + b + 2, y, f"{a + b:.0f} W", va="center", fontsize=VAL, color=INK)
ax.set_yticks(ys)
ax.set_yticklabels([label(r["workload"]) for r in order])
ax.set_xlabel("Idle-clock power removed (cbase $-$ cgate0), W", fontsize=7.5)
ax.set_xlim(0, 172)
style(ax)
ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=1, frameon=False, handlelength=1.2)
save(fig, "breakdown")
plt.close(fig)

# ---------------------------------------------------------------- fig: gated-fraction heatmap
hm_rows = rows
fig, ax = plt.subplots(figsize=(COL_W, 3.7))
cmap = LinearSegmentedColormap.from_list("seqblue", SEQ)
import numpy as np
data = np.ma.masked_array([[r[f"{t}_gated_pct"] for t in TYPES] for r in hm_rows],
                          mask=[[not r[f"{t}_used"] for t in TYPES] for r in hm_rows])
cmap.set_bad("#efefef")  # never-used units: neutral gray, gated 100% of the run
im = ax.imshow(data, cmap=cmap, vmin=0, vmax=100, aspect="auto")
for i, r in enumerate(hm_rows):
    for j, t in enumerate(TYPES):
        v = r[f"{t}_gated_pct"]
        used = r[f"{t}_used"]
        ax.text(j, i, f"{v:.0f}" if used else "n/u", ha="center", va="center", fontsize=VAL,
                color=("white" if v > 60 else INK) if used else INK2, style="normal" if used else "italic")
ax.set_xticks(np.arange(-0.5, len(TYPES)), minor=True)
ax.set_yticks(np.arange(-0.5, len(hm_rows)), minor=True)
ax.grid(which="minor", color="white", linewidth=1.2)
ax.tick_params(which="minor", length=0)
ax.set_xticks(range(len(TYPES)))
ax.set_xticklabels(TYPES, rotation=40, ha="left", rotation_mode="anchor")
ax.set_yticks(range(len(hm_rows)))
ax.set_yticklabels([label(r["workload"]) for r in hm_rows])
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.xaxis.tick_top()
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
cb.set_label("% of unit-cycles clock-gated (cgate0)", color=INK2)
cb.outline.set_visible(False)
cb.ax.tick_params(length=2, width=0.5)
save(fig, "gated_heatmap")
plt.close(fig)

# ---------------------------------------------------------------- fig: real A100 vs simulated busy
busy = read("real_a100/busy_vs_sim.csv")
units = ["SP", "DP", "INT", "SFU", "TENSOR"]
fig, grid = plt.subplots(2, 3, figsize=(COL_W, 3.5), sharex=True, sharey=True)
axs = list(grid.flat)
fig.delaxes(axs[5])  # the sixth cell holds the key instead of a panel
floor = 0.03
for ax, t in zip(axs, units):
    pts = [(max(float(b["real_busy_pct"]), floor), max(float(b["sim_busy_pct"]), floor), b["workload"])
           for b in busy if b["unit"] == t and (float(b["real_busy_pct"]) > 0 or float(b["sim_busy_pct"]) > 0)]
    ax.plot([floor, 100], [floor, 100], color=AXIS, linewidth=0.7, zorder=1)
    show = {"DP": {"dgemm", "jacobi"}, "SFU": {"attention", "softmax", "wmma_gemm", "blackscholes"},
            "TENSOR": {"wmma_gemm", "attention"}, "SP": set(), "INT": set()}[t]
    for x, y, w in pts:
        if x == floor and y == floor:
            continue  # under 0.03% on both sides: nothing to compare
        off = (x == floor) != (y == floor)  # zero on exactly one side
        ax.scatter([x], [y], s=22, color=ORANGE if off else BLUE, edgecolor="white", linewidth=0.5, zorder=3)
        if w in show and not off:
            left = w in ("blackscholes", "dgemm") or (w == "wmma_gemm" and t == "TENSOR") \
                or (w == "attention" and t == "SFU")
            ax.annotate(w.replace("_gemm", ""), (x, y), xytext=(-3, 1) if left else (3, -6),
                        textcoords="offset points", fontsize=6.5, color=INK2, ha="right" if left else "left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(floor * 0.8, 130)
    ax.set_ylim(floor * 0.8, 130)
    ax.set_title(t, color=INK, pad=2)
    style(ax, "both")
    ax.set_xticks([0.1, 1, 10, 100])
    ax.set_xticklabels([".1", "1", "10", "100"], fontsize=7)
    ax.set_yticks([0.1, 1, 10, 100])
    ax.set_yticklabels([".1", "1", "10", "100"], fontsize=7)
    ax.minorticks_off()
grid[1, 1].xaxis.set_tick_params(labelbottom=True)
grid[0, 2].xaxis.set_tick_params(labelbottom=True)  # its lower neighbour is the key
for ax in (grid[0, 0], grid[1, 0]):
    ax.set_ylabel("Accel-Sim, %")
fig.supxlabel("Real A100 pipe busy (Nsight Compute), %", fontsize=8, color=INK2)
from matplotlib.lines import Line2D  # noqa: E402
key = [Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor=c, markeredgecolor="white",
              label=lab) for c, lab in [(BLUE, "used on\nboth sides"), (ORANGE, "0 on one side\n(axis edge)")]]
fig.legend(handles=key, loc="center", bbox_to_anchor=(0.84, 0.3), frameon=False, labelspacing=1.2,
           handletextpad=0.3, fontsize=7)
save(fig, "ncu_vs_sim")
plt.close(fig)

# ---------------------------------------------------------------- fig: LAMMPS kernel mix, sim vs real
mix = read("lammps_kernel_mix.csv")
groups = [r["group"] for r in mix]
sim = {r["group"]: float(r["sim_pct_cycles"]) for r in mix}
real = {r["group"]: float(r["real_l40s_pct_time"]) for r in mix}
fig, ax = plt.subplots(figsize=(COL_W, 2.7))
ys = list(range(len(groups)))[::-1]
ax.barh([y + 0.19 for y in ys], [sim.get(g, 0) for g in groups], height=0.34, color=BLUE,
        label="Accel-Sim (A100 model), % of cycles", edgecolor="white", linewidth=0.4)
ax.barh([y - 0.19 for y in ys], [real.get(g, 0) for g in groups], height=0.34, color=ORANGE,
        label="Real L40S (nsys), % of GPU time", edgecolor="white", linewidth=0.4)
for y, g in zip(ys, groups):
    ax.text(sim.get(g, 0) + 1, y + 0.19, f"{sim.get(g, 0):.1f}", va="center", fontsize=VAL, color=INK)
    ax.text(real.get(g, 0) + 1, y - 0.19, f"{real.get(g, 0):.1f}", va="center", fontsize=VAL, color=INK)
ax.set_yticks(ys)
ax.set_yticklabels(groups)
ax.set_xlim(0, 100)
ax.set_xlabel("Share of one regular MD step, %")
style(ax)
ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), frameon=False, handlelength=1.2)
save(fig, "lammps_mix")
plt.close(fig)
# ---------------------------------------------------------------- fig: real A100 board power vs simulated
bp = {r["workload"]: r for r in read("real_a100/board_power.csv")}
order = sorted(bp.values(), key=lambda r: float(r["real_W"]))
fig, ax = plt.subplots(figsize=(COL_W, 3.6))
ys = list(range(len(order)))
h = 0.26
for i, (k, name, c) in enumerate([("sim_cbase_W", "Accel-Sim, ungated baseline (cbase)", ORANGE),
                                  ("real_W", "Real A100-PCIE (nvidia-smi, median)", INK2),
                                  ("sim_gate_W", "Accel-Sim, AccelWattch only (gate)", BLUE)]):
    ax.barh([y + (1 - i) * h for y in ys], [float(r[k]) for r in order], height=h * 0.86, color=c,
            label=name, edgecolor="white", linewidth=0.4)
for y, r in zip(ys, order):
    ax.text(float(r["real_W"]) + 4, y, f"{float(r['real_W']):.0f}", va="center", fontsize=VAL, color=INK)
ax.axvline(250, color=INK2, linewidth=0.8, linestyle="--", zorder=0, label="A100-PCIE power cap (250 W)")
ax.set_yticks(ys)
ax.set_yticklabels([r["workload"] for r in order])
ax.set_xlabel("Board / simulated power, W")
ax.set_xlim(0, 440)
style(ax)
ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=1, frameon=False, handlelength=1.2)
save(fig, "board_power")
plt.close(fig)
print("figures written to", OUTF)
