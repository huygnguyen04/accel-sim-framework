#!/usr/bin/env python3
"""Cut a raw LAMMPS NVBit trace down to one neighbor-list period, for Accel-Sim.

usage: select_lmp_window.py <raw traces dir> [--steps N]

The raw dir holds kernelslist_ctx_* (kernel-*.trace.xz and Memcpy lines, in launch order)
and the traced kernel files. LAMMPS rebuilds its neighbor list every ~8 steps
(NPairKokkosBuildFunctor, ~half the GPU time); every step starts with
FixNVEKokkosInitialIntegrateFunctor. The window is whole MD steps, from the start of the
step with the first neighbor build up to the start of the step with the next one (one full
rebuild period, so the kernel mix is time-representative). With only one build traced, it
runs to the last complete step; --steps N caps the window at N steps.

Kernels outside the window are deleted and the kernelslist is rewritten in place. The
kept kernels' header '-binary version = 89' (Ada, L40S) is relabelled 86 (Ampere GA10x,
same SASS family), since this Accel-Sim has no opcode map for 89.
"""
import glob, lzma, os, subprocess, sys
from collections import Counter

d = sys.argv[1]
cap = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 10 ** 9
lists = sorted(glob.glob(os.path.join(d, "kernelslist_ctx_*")), key=lambda p: -os.path.getsize(p))
if not lists:
    sys.exit("no kernelslist_ctx_* in " + d)
for extra in lists[1:]:
    print("NOTE: ignoring second context list", extra)
klist = lists[0]
lines = [l.rstrip("\n") for l in open(klist) if l.strip()]


def header(f):
    h = {}
    with lzma.open(os.path.join(d, f), "rt", errors="replace") as fh:
        for _ in range(40):
            l = fh.readline()
            if not l:
                break
            if l.startswith("-") and "=" in l:
                k, v = l[1:].split("=", 1)
                h[k.strip()] = v.strip()
    return h


ent = []  # (line, kernel name or None)
for l in lines:
    if l.startswith("kernel-"):
        ent.append((l, header(l).get("kernel name", "?")))
    else:
        ent.append((l, None))
kern = [i for i, (_, n) in enumerate(ent) if n is not None]
print(f"raw: {len(kern)} kernels, {len(ent) - len(kern)} other lines")

step = [i for i in kern if "FixNVEKokkosInitialIntegrate" in ent[i][1]]
build = [i for i in kern if "NPairKokkosBuildFunctor" in ent[i][1]]
print(f"step starts: {len(step)}, neighbor builds: {len(build)}")
if len(step) < 2:
    sys.exit("fewer than 2 step starts in the traced range (need one complete step): widen RANGE")


def step_of(i):
    s = [j for j in step if j <= i]
    return s[-1] if s else None


if not build:
    # Regular steps only (no neighbor build): take whole steps from the first step start.
    # The build kernel (~17 ms per rebuild on the L40S) is too large to trace and simulate.
    start, end, kind = step[0], step[-1], "regular step(s), no neighbor build"
else:
    start = step_of(build[0])
    if start is None:
        sys.exit("first neighbor build has no step start before it: start RANGE earlier")
    if len(build) > 1:
        end = step_of(build[1])           # exclusive
        kind = "one full rebuild period"
    else:
        end = step[-1]                     # drop the last, possibly incomplete, step
        kind = "partial period"
steps_in = [j for j in step if start <= j < end]
if len(steps_in) > cap:
    end = steps_in[cap]
    steps_in = steps_in[:cap]
    if build:
        kind = "partial period"
print(f"window: {len(steps_in)} MD steps, entries {start}..{end - 1}, {kind}")

keep = ent[start:end]
keepk = {l for l, n in keep if n is not None}
for l, n in ent:
    if n is not None and l not in keepk:
        os.remove(os.path.join(d, l))
with open(klist, "w") as f:
    for l, _ in keep:
        f.write(l + "\n")

def short(n):
    """LAMMPS functor name for Kokkos kernels, else the first 60 characters."""
    if "LAMMPS_NS::" in n:
        return n.split("LAMMPS_NS::", 1)[1].split("<")[0].split(",")[0].split(">")[0]
    return n[:60]


c = Counter(short(n) for _, n in keep if n is not None)
print(f"kept {len(keepk)} kernels:")
for k, v in c.most_common():
    print(f"  {v:5d}  {k}")

vers = Counter()
for l in keepk:
    p = os.path.join(d, l)
    vers[header(l).get("binary version", "?")] += 1
    cmd = (f"xz -dc '{p}' | sed '1,40s/^-binary version = 89$/-binary version = 86/' "
           f"| xz -T4 -1 > '{p}.new' && mv '{p}.new' '{p}'")
    subprocess.run(["bash", "-o", "pipefail", "-c", cmd], check=True)
print("binary versions before relabel:", dict(vers))
