"""Generates the LaTeX tables and the capacity figure of the thesis from the measured data in the repository.

Run from the repository root with the project .venv (matplotlib needed for the figure):
    .venv/Scripts/python.exe docs/thesis/overleaf/tools/make_tables.py

Inputs : docs/accel_tflm_integration/board_run_2026-10-18/sweep_results.json   (16-case board sweep, checked on the PC)
         docs/accel_limits/summary.csv, probes.csv                              (HLS capacity study)
Outputs: docs/thesis/overleaf/tables/sweep_table.tex, capacity_table.tex
         docs/thesis/overleaf/figures/sweep_timing.png (copy), capacity.png
"""
import csv
import json
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
OUT = os.path.join(ROOT, "docs", "thesis", "overleaf")
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)


def sci(x):
    """1.6e-07 -> $1.6\\times10^{-7}$"""
    m, e = ("%.1e" % x).split("e")
    return "$%s\\times10^{%d}$" % (m, int(e))


# ------------------------------------------------------------------ sweep table
rows = json.load(open(os.path.join(ROOT, "docs", "accel_tflm_integration", "board_run_2026-10-18", "sweep_results.json")))
lines = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
         r"Case & Neurons $\times$ dims & Steps & Spikes & $\max|y|$ & Core vs.\ Nengo & Core vs.\ SW & SW (ms/step) & Core (ms/step) & Faster \\",
         r"\midrule"]
for r in rows:
    name = r["name"].replace("_", r"\_")
    lines.append("%s & $%d\\times%d$ & %d & %d & %.2f & %s & %s & %.1f & %.2f & $%.0f\\times$ \\\\" % (
        name, r["n"], r["d"], r["steps"], r["spikes"], r["signal"], sci(r["hw_err"]),
        "identical" if r["hw_sw_identical"] else sci(r["hw_vs_sw"]), r["sw_ms"], r["hw_ms"], r["speedup"]))
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tables", "sweep_table.tex"), "w").write("\n".join(lines) + "\n")
print("sweep_table.tex:", len(rows), "rows; max error over all cases %.1e; speed-up %.0f..%.0f" % (
    max(max(r["sw_err"], r["hw_err"]) for r in rows), min(r["speedup"] for r in rows), max(r["speedup"] for r in rows)))

# ------------------------------------------------------------------ capacity table
summ = list(csv.DictReader(open(os.path.join(ROOT, "docs", "accel_limits", "summary.csv"))))
by = {}
for r in summ:
    by.setdefault(int(r["dims"]), {})[int(r["bram18_budget"])] = r
lines = [r"\begin{tabular}{rrrrrrrr}", r"\toprule",
         r"MAX\_DIM & \multicolumn{2}{c}{$\le 216$ BRAM18 (50\%)} & \multicolumn{2}{c}{$\le 382$ BRAM18 (88\%)} & LUT & DSP & $F_{max}$ (MHz) \\",
         r" & neurons & BRAM18 & neurons & BRAM18 & (k) & & \\", r"\midrule"]
for d in sorted(by):
    a, b = by[d].get(216), by[d].get(382)
    ref = a or b
    lines.append("%d & %s & %s & %s & %s & %.1f & %s & %.0f \\\\" % (
        d, a["max_neurons"] if a else "-", a["bram18"] if a else "-", b["max_neurons"] if b else "-", b["bram18"] if b else "-",
        int(ref["lut"]) / 1000.0, ref["dsp"], float(ref["fmax_mhz"])))
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tables", "capacity_table.tex"), "w").write("\n".join(lines) + "\n")
print("capacity_table.tex: dims", sorted(by))

# ------------------------------------------------------------------ figures
shutil.copy(os.path.join(ROOT, "docs", "accel_tflm_integration", "board_run_2026-10-18", "sweep_timing.png"),
            os.path.join(OUT, "figures", "sweep_timing.png"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6.2, 3.8))
for budget, label, style in ((216, "50% of the device's BRAM (216 BRAM18)", "o-"), (382, "88% of the device's BRAM (382 BRAM18)", "s--")):
    xs = [d for d in sorted(by) if budget in by[d]]
    ax.plot(xs, [int(by[d][budget]["max_neurons"]) for d in xs], style, label=label, color="#1f6f8b" if budget == 216 else "#9aa7b0")
ax.scatter([128], [32], marker="*", s=160, color="#c0392b", zorder=5, label="core built and run on the board (32 x 128)")
ax.set_xscale("log", base=2)
ax.set_yscale("log", base=2)
ax.set_xlabel("MAX_DIM (largest dimension)")
ax.set_ylabel("largest NEURONS_CAPACITY")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figures", "capacity.png"), dpi=200)
print("figures written")
