"""Writes the board-result tables of the paper from the measured data, so that no number in them is typed by hand.
Input: docs/accel_tflm_integration/board_run_2026-12-24/sweep_<build>.json (from sweep_report.py), four builds.
Run from the repository root:   python docs/thesis/overleaf_ieee/tools/make_board_tables.py
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
RUN = os.path.join(ROOT, "docs", "accel_tflm_integration", "board_run_2026-12-24")
TABLES = os.path.join(ROOT, "docs", "thesis", "overleaf_ieee", "tables")
BUILDS = ("O0_off", "O0_on", "O2_off", "O2_on")
rows = {b: json.load(open(os.path.join(RUN, "sweep_%s.json" % b))) for b in BUILDS}


def sci(v):
    e = int(math.floor(math.log10(v)))
    return "$%.1f\\times10^{%d}$" % (v / 10 ** e, e)


def ms(v):
    return "%.0f" % v if v >= 100 else "%.1f" % v if v >= 10 else "%.2f" % v if v >= 1 else "%.3f" % v


def size(r):
    return "$%d\\times%d$" % (r["n"], r["d"])


def write(name, header_lines, body):
    with open(os.path.join(TABLES, name), "w", newline="\n") as f:
        f.write("\n".join(header_lines + body + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    print("wrote", name)


write("sweep_table.tex",
      ["\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
       "Case & Neurons $\\times$ dims & Steps & Spikes & $\\max|y|$ & Core vs.\\ Nengo & Core vs.\\ SW & SW (ms/step) & Core (ms/step) & Speed-up \\\\",
       "\\midrule"],
      ["%s & %s & %d & %d & %.2f & %s & %s & %s & %s & $%.0f\\times$ \\\\" % (
          r["name"].replace("_", "\\_"), size(r), r["steps"], r["spikes"], r["signal"], sci(r["hw_err"]),
          "identical" if r["hw_sw_identical"] else sci(r["hw_vs_sw"]), ms(r["sw_ms"]), ms(r["hw_ms"]), r["speedup"])
       for r in rows["O2_on"]])

body = []
for i, r in enumerate(rows["O0_off"]):
    body.append("%s & %s \\\\" % (size(r), " & ".join("%s & %s" % (ms(rows[b][i]["sw_ms"]), ms(rows[b][i]["hw_ms"])) for b in BUILDS)))
write("builds_table.tex",
      ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
       " & \\multicolumn{2}{c}{\\code{-O0}, caches off} & \\multicolumn{2}{c}{\\code{-O0}, caches on} & \\multicolumn{2}{c}{\\code{-O2}, caches off} & \\multicolumn{2}{c}{\\code{-O2}, caches on} \\\\",
       "Neurons $\\times$ dims & SW & Core & SW & Core & SW & Core & SW & Core \\\\", "\\midrule"],
      body)

write("core_time_table.tex",
      ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
       "$n\\times d$ & Step & Core & Write $x$ & Read $y$ & Rest & With reload \\\\", "\\midrule"],
      ["%s & %.1f & %.1f & %.1f & %.1f & %.1f & %.1f \\\\" % (
          size(r), r["hw_ms"] * 1e3, r["core_us"]["start_done"], r["core_us"]["write_x"], r["core_us"]["read_y"],
          r["rest_us"], r["core_us"]["reload_start_done"]) for r in rows["O2_on"]])
