"""
Turns the UART capture of the size-sweep run (accel_verify_app built with -DSNN_SWEEP) into a table, checking every case
independently on the PC against Nengo.

    python docs/accel_tflm_integration/sweep_report.py <uart log> [--out sweep_results.md] [--json sweep_results.json]
    python docs/accel_tflm_integration/sweep_report.py --selftest        # the checker passes a perfect log and rejects a corrupted one

Per case it reports: software and hardware (accelerator core) output error against Nengo (largest absolute difference over
every step and output dimension), hardware against software, the number of values over the tolerance, how much signal there
was (Nengo spikes, largest |output|), and the replay time of both backends from the board's hardware timer (ticks of 10.24 us,
24-bit counter, wraps at 16,777,216 ticks = 172 s; a case near that is flagged).

A build with -DSNN_CORE_TIMING also prints, after each hardware run, the time of the separate pieces of one hardware step
(core start to done, writing the input, reading the output, start to done with the weights reloaded). They are reported in
a second table.
"""
import argparse
import json
import os
import re
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "docs", "uart_dump_vs_nengo")]

import compare_device_to_nengo as base   # noqa: E402
import make_reference_data as mrd       # noqa: E402

TICK = 10.24e-6
WRAP_TICKS = 2 ** 24


def parse_timing(path):
    """{case: {'sw': ticks, 'hw': ticks, 'core': {piece: seconds per call}}} from the 'The total execution time is N' lines."""
    out, case, backend, piece = {}, None, None, None
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip("\r\n \x00")
            m = re.match(r"^=== (\S+): (\d+) neurons", line)
            if m:
                case, backend, piece = m.group(1), None, None
                out.setdefault(case, {})
                continue
            if line.startswith("--- software"):
                backend = "sw"
            elif line.startswith("--- hardware"):
                backend = "hw"
            elif line.startswith("--- core timing"):
                backend = "core"
            m = re.match(r"^TIMING (\S+) (\d+)$", line)
            if m:
                piece = (m.group(1), int(m.group(2)))
            m = re.match(r"^The total execution time is (\d+)", line)
            if m and case and backend == "core" and piece:
                out[case].setdefault("core", {})[piece[0]] = int(m.group(1)) * TICK / piece[1]
                piece = None
            elif m and case and backend in ("sw", "hw"):
                out[case][backend] = int(m.group(1))
    return out


def check(dumps, timing, cases, capacity=(32, 128)):
    rows, ok = [], True
    for c in cases:
        name, n, d, steps = c["name"], c["n"], c["dims"], c["steps"]
        ref = np.asarray(c["ref"], np.float64)
        tol = max(1e-3, 10 * c["err"])
        row = dict(name=name, n=n, d=d, steps=steps, spikes=c.get("spikes"), signal=float(np.abs(ref).max()), tol=tol, problems=[])
        outs = {}
        for tag in ("sw", "hw"):
            key = "%s/%s" % (name, tag)
            fits = n <= capacity[0] and d <= capacity[1]
            if key not in dumps:
                if tag == "sw" or fits:
                    row["problems"].append("no %s dump" % tag)
                continue
            dm = dumps[key]
            if (dm["steps"], dm["in_dims"], dm["out_dims"]) != (steps, d, d):
                row["problems"].append("%s dump has the wrong shape" % tag)
                continue
            got = base.bits_to_float32(dm["outputs"].ravel()).reshape(steps, d)
            if not np.array_equal(dm["inputs"], base.float32_to_bits(c["x"].astype(np.float32).ravel()).reshape(steps, d)):
                row["problems"].append("%s: the board was not fed Nengo's input" % tag)
            err = np.abs(got.astype(np.float64) - ref)
            row[tag + "_err"] = float(err.max())
            row[tag + "_over"] = int((err > tol).sum())
            if not np.isfinite(got).all():
                row["problems"].append("%s output not finite" % tag)
            if row[tag + "_over"]:
                row["problems"].append("%s: %d values over tolerance" % (tag, row[tag + "_over"]))
            outs[tag] = got
        if "sw" in outs and "hw" in outs:
            row["hw_vs_sw"] = float(np.abs(outs["hw"].astype(np.float64) - outs["sw"]).max())
            row["hw_sw_identical"] = bool(np.array_equal(outs["hw"], outs["sw"]))
            if row["hw_vs_sw"] > tol:
                row["problems"].append("hardware and software differ by %.2e" % row["hw_vs_sw"])
        t = timing.get(name, {})
        for tag in ("sw", "hw"):
            if tag in t:
                row[tag + "_ms"] = t[tag] * TICK / steps * 1e3
                if t[tag] > 0.9 * WRAP_TICKS:
                    row["problems"].append("%s timer close to its wrap, time unreliable" % tag)
        if "sw_ms" in row and "hw_ms" in row:
            row["speedup"] = row["sw_ms"] / row["hw_ms"]
        core = t.get("core")
        if core and "hw_ms" in row:
            missing = {"start_done", "reload_start_done", "write_x", "read_y"} - set(core)
            if missing:
                row["problems"].append("core timing incomplete: %s" % ", ".join(sorted(missing)))
            else:
                row["core_us"] = {k: v * 1e6 for k, v in core.items()}
                row["rest_us"] = row["hw_ms"] * 1e3 - sum(row["core_us"][k] for k in ("start_done", "write_x", "read_y"))
        row["ok"] = not row["problems"]
        ok &= row["ok"]
        rows.append(row)
    return rows, ok


def fmt(v, f):
    return "-" if v is None else f % v


def markdown(rows, ok, log_name):
    out = ["| case | neurons x dims | steps | Nengo spikes | max abs output | sw vs Nengo | core vs Nengo | core vs sw | ms/step sw | ms/step core | speed-up | verdict |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| %s | %d x %d | %d | %s | %.2f | %s | %s | %s | %s | %s | %s | **%s** |" % (
            r["name"], r["n"], r["d"], r["steps"], r["spikes"], r["signal"], fmt(r.get("sw_err"), "%.1e"),
            fmt(r.get("hw_err"), "%.1e"), ("identical" if r.get("hw_sw_identical") else fmt(r.get("hw_vs_sw"), "%.1e")) if "hw_vs_sw" in r else "-",
            fmt(r.get("sw_ms"), "%.2f"), fmt(r.get("hw_ms"), "%.3f"), fmt(r.get("speedup"), "%.0fx"), "PASS" if r["ok"] else "FAIL: " + "; ".join(r["problems"])))
    timed = [r for r in rows if "core_us" in r]
    if timed:
        out += ["", "## Where one hardware step goes (microseconds)", "",
                "| case | neurons x dims | whole step | core start to done | write input | read output | rest (TFLM + kernel) | start to done with weight reload |",
                "|---|---|---|---|---|---|---|---|"]
        for r in timed:
            c = r["core_us"]
            out.append("| %s | %d x %d | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |" % (
                r["name"], r["n"], r["d"], r["hw_ms"] * 1e3, c["start_done"], c["write_x"], c["read_y"], r["rest_us"],
                c["reload_start_done"]))
    return "# Size sweep on the board (from %s)\n\n%s\n\nOVERALL: %s\n" % (log_name, "\n".join(out), "PASS" if ok else "FAIL")


def fake_log(cases, corrupt=False):
    lines = []
    for c in cases:
        lines.append("=== %s: %d neurons, %d-D, %d steps ===" % (c["name"], c["n"], c["dims"], c["steps"]))
        for tag, word in (("sw", "software (MicroBlaze)"), ("hw", "hardware (accelerator core)")):
            if tag == "hw" and (c["n"] > 32 or c["dims"] > 128):
                continue
            lines.append("--- %s backend ---" % word)
            lines.append("The total execution time is %d" % (1000 * c["steps"]))
            out = np.asarray(c["ref"], np.float32).copy()
            if corrupt and tag == "hw" and c["name"] == cases[1]["name"]:
                out[2, 0] += 0.02
            lines.append("DUMP_BEGIN %s/%s %d %d %d" % (c["name"], tag, c["steps"], c["dims"], c["dims"]))
            for s in range(c["steps"]):
                lines.append("S %d %s %s" % (s, " ".join("%x" % v for v in base.float32_to_bits(c["x"][s].astype(np.float32))),
                                              " ".join("%x" % v for v in base.float32_to_bits(out[s]))))
            lines.append("DUMP_END %s/%s" % (c["name"], tag))
            if tag == "hw":   # a core-timing block, which must not overwrite the replay time above
                lines.append("--- core timing ---")
                for piece, reps in (("start_done", 1000), ("reload_start_done", 100), ("write_x", 1000), ("read_y", 1000)):
                    lines.append("TIMING %s %d" % (piece, reps))
                    lines.append("The total execution time is %d" % reps)
    return "\r\n".join(lines) + "\r\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("uart_log", nargs="?")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "sweep_results.md"))
    ap.add_argument("--json", default=os.path.join(HERE, "sweep_results.json"))
    a = ap.parse_args()
    cases = mrd.build_sweep_cases()
    if a.selftest:
        res = []
        for corrupt in (False, True):
            path = os.path.join(tempfile.mkdtemp(), "fake.txt")
            open(path, "w").write(fake_log(cases, corrupt))
            rows, ok = check(base.parse_uart_log(path), parse_timing(path), cases)
            hw_rows = [r for r in rows if "hw_ms" in r]
            assert hw_rows and all(abs(r["hw_ms"] - 1000 * TICK * 1e3) < 1e-9 and abs(r["core_us"]["write_x"] - TICK * 1e6) < 1e-9
                                   for r in hw_rows), "timing lines were read wrongly"
            print("selftest,", "corrupted" if corrupt else "perfect", "log ->", "PASS" if ok else "FAIL")
            res.append(ok)
        good = res == [True, False]
        print("SELFTEST:", "OK" if good else "BROKEN")
        sys.exit(0 if good else 1)
    if not a.uart_log:
        ap.error("give a UART log or --selftest")
    rows, ok = check(base.parse_uart_log(a.uart_log), parse_timing(a.uart_log), cases)
    text = markdown(rows, ok, os.path.basename(a.uart_log))
    open(a.out, "w").write(text)
    json.dump(rows, open(a.json, "w"), indent=1)
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
