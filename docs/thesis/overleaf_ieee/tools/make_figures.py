"""Draws the two result figures of the IEEE-format paper at the sizes of an IEEE page (7.16 in wide for figure*, 3.5 in for one column),
from the measured data in the repository. Run from the repository root with the project .venv (matplotlib):
    .venv/Scripts/python.exe docs/thesis/overleaf_ieee/tools/make_figures.py
The board tables are written by make_board_tables.py next to this file.
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
OUT = os.path.join(ROOT, "docs", "thesis", "overleaf_ieee", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})

# ---- timing and speed-up (figure*, 7.1 in wide): times of the optimized build, speed-up of all four builds
RUN = os.path.join(ROOT, "docs", "accel_tflm_integration", "board_run_2026-12-24")
builds = {b: json.load(open(os.path.join(RUN, "sweep_%s.json" % b))) for b in ("O0_off", "O0_on", "O2_off", "O2_on")}
rows = builds["O2_on"]
names = ["%dx%d" % (r["n"], r["d"]) for r in rows]
x = np.arange(len(rows)); w = 0.4
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4))
ax[0].bar(x - w / 2, [r["sw_ms"] for r in rows], w, label="software on the MicroBlaze (-O2, caches on)", color="#9aa7b0")
ax[0].bar(x + w / 2, [r["hw_ms"] for r in rows], w, label="accelerator core (-O2, caches on)", color="#1f6f8b")
ax[0].set_yscale("log"); ax[0].set_ylim(top=300); ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=60, ha="right")
ax[0].set_ylabel("time per timestep (ms)"); ax[0].set_xlabel("neurons x dimensions"); ax[0].legend(); ax[0].grid(alpha=0.3, axis="y")
for b, label, style, col in (("O2_on", "-O2, caches on", "o-", "#1f6f8b"), ("O0_on", "-O0, caches on", "s--", "#7f8c97"),
                             ("O2_off", "-O2, caches off", "^:", "#c0392b"), ("O0_off", "-O0, caches off", "v-.", "#b58900")):
    ax[1].plot(x, [r["speedup"] for r in builds[b]], style, label=label, color=col, markersize=3, linewidth=1)
ax[1].set_yscale("log"); ax[1].set_ylim(top=3000); ax[1].set_xticks(x); ax[1].set_xticklabels(names, rotation=60, ha="right")
ax[1].set_ylabel("speed-up (software / core)"); ax[1].set_xlabel("neurons x dimensions"); ax[1].legend(ncol=2); ax[1].grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "sweep_timing.pdf")); fig.savefig(os.path.join(OUT, "sweep_timing.png"), dpi=300)
plt.close(fig)

# ---- capacity (single column, 3.4 in wide)
summ = list(csv.DictReader(open(os.path.join(ROOT, "docs", "accel_limits", "summary.csv"))))
by = {}
for r in summ:
    by.setdefault(int(r["dims"]), {})[int(r["bram18_budget"])] = r
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for budget, label, style, col in ((216, "50% of BRAM (216 BRAM18)", "o-", "#1f6f8b"), (382, "88% of BRAM (382 BRAM18)", "s--", "#7f8c97")):
    xs = [d for d in sorted(by) if budget in by[d]]
    ax.plot(xs, [int(by[d][budget]["max_neurons"]) for d in xs], style, label=label, color=col, markersize=3, linewidth=1)
ax.scatter([128], [32], marker="*", s=70, color="#c0392b", zorder=5, label="built and run (32 x 128)")
ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
ax.set_xlabel("MAX_DIM"); ax.set_ylabel("largest neuron capacity"); ax.grid(alpha=0.3, which="both"); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "capacity.pdf")); fig.savefig(os.path.join(OUT, "capacity.png"), dpi=300)
print("figures written to", OUT)
