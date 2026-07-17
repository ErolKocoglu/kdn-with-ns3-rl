#!/usr/bin/env python3
"""
plot_topology.py

Reads iccn-topology-positions.csv (written by the ns-3 program
iccn-topology.cc) and draws a Fig.2-style picture of the simulated
ICCN deployment: the macro cell, the MBS at the center, the CF-APs in
the deployment annulus, and every UE colored by which AP it *actually*
associated with in the ns-3 simulation (real 802.11 scanning/RSSI,
not a hand-computed guess).

Usage:
    python3 plot_topology.py [csv_path] [output_png]
"""

import csv
import sys
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "iccn-topology-positions.csv"
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else "iccn-topology.png"

mbs = None
cf_aps = []   # (id, x, y)
ues = []      # (id, x, y, assoc)
macro_radius = None
r_inner = None

with open(CSV_PATH, newline="") as f:
    reader = csv.reader(f)
    header = next(reader)
    for row in reader:
        kind = row[0]
        if kind == "MBS":
            mbs = (float(row[2]), float(row[3]))
        elif kind == "CF-AP":
            cf_aps.append((int(row[1]), float(row[2]), float(row[3])))
        elif kind == "UE":
            ues.append((int(row[1]), float(row[2]), float(row[3]), row[4]))
        elif kind == "META":
            macro_radius = float(row[2])
            r_inner = float(row[3])

fig, ax = plt.subplots(figsize=(9, 9))

# Macro cell boundary and CF-AP deployment annulus (paper's Fig. 2)
ax.add_patch(Circle(mbs, macro_radius, fill=False, linestyle="-", edgecolor="#888888",
                     linewidth=1.5, label="Macro cell boundary (R)"))
ax.add_patch(Circle(mbs, r_inner, fill=False, linestyle="--", edgecolor="#bbbbbb",
                     linewidth=1.2, label="CF-AP inner deployment radius (r)"))

# Build a stable color per AP name (MBS + each CF-AP) so UEs served by the
# same AP share a color -- makes the real (simulated) association pattern
# easy to read at a glance.
palette = plt.cm.tab10.colors + plt.cm.Set2.colors
ap_names = ["MBS"] + [f"CF-AP-{i}" for i, _, _ in cf_aps]
color_of = {name: palette[i % len(palette)] for i, name in enumerate(ap_names)}
color_of["NONE"] = "#333333"
color_of["unknown"] = "#333333"

# Draw a thin line from each UE to the AP it actually associated with
for uid, x, y, assoc in ues:
    if assoc == "MBS":
        ax_, ay_ = mbs
    elif assoc.startswith("CF-AP-"):
        idx = int(assoc.split("-")[-1])
        ax_, ay_ = cf_aps[idx][1], cf_aps[idx][2]
    else:
        continue
    ax.plot([x, ax_], [y, ay_], color=color_of.get(assoc, "#999999"),
             linewidth=0.7, alpha=0.5, zorder=1)

# UEs
for uid, x, y, assoc in ues:
    ax.scatter([x], [y], s=45, color=color_of.get(assoc, "#333333"),
               edgecolor="black", linewidth=0.4, zorder=3)

# CF-APs
for i, x, y in cf_aps:
    name = f"CF-AP-{i}"
    ax.scatter([x], [y], s=220, marker="^", color=color_of[name],
               edgecolor="black", linewidth=1.0, zorder=4)
    ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)

# MBS
ax.scatter([mbs[0]], [mbs[1]], s=520, marker="*", color=color_of["MBS"],
           edgecolor="black", linewidth=1.2, zorder=5)
ax.annotate("MBS", mbs, textcoords="offset points", xytext=(8, 8),
            fontsize=11, fontweight="bold")

n_assoc = sum(1 for *_ , a in ues if a not in ("NONE", "unknown", ""))
ax.set_title(
    f"ICCN topology (ns-3): macro cell R={macro_radius:.0f} m, "
    f"CF-AP annulus [{r_inner:.0f}, {macro_radius:.0f}] m\n"
    f"{len(cf_aps)} CF-APs, {len(ues)} UEs "
    f"({n_assoc} associated via real 802.11 scanning)"
)
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_aspect("equal", adjustable="box")
pad = macro_radius * 0.15
ax.set_xlim(mbs[0] - macro_radius - pad, mbs[0] + macro_radius + pad)
ax.set_ylim(mbs[1] - macro_radius - pad, mbs[1] + macro_radius + pad)
ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUT_PATH, dpi=160)
print(f"Wrote {OUT_PATH}")
