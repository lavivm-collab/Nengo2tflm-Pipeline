"""
PC-side check of what the board's accel_verify_app computed (UART dump) against Nengo, for the fused models, for both
backends, and of the two backends against each other.

    python docs/accel_tflm_integration/compare_uart_dump.py <uart log>            # check a real board capture
    python docs/accel_tflm_integration/compare_uart_dump.py --selftest            # prove the checker can pass and fail

Run from the repo root with the project .venv. The dump format is the one of firmware/verify_app: per backend a
`DUMP_BEGIN <case>/<sw|hw> <steps> <in dims> <out dims>` block of `S <step> <input bits> <output bits>` lines, every float
as its exact 32-bit pattern. Networks too big for the core only have a `sw` block.
"""
import argparse
import os
import struct
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "docs", "uart_dump_vs_nengo")]

import compare_device_to_nengo as base   # noqa: E402  (parser and float/bit helpers of the original check)
import make_reference_data as mrd       # noqa: E402

TOL = 1e-3


def check(dumps, cases):
    """Returns (rows, ok). rows: one dict per case with the numbers for the table."""
    rows, ok = [], True
    for c in cases:
        name, steps, dims = c["name"], c["steps"], c["dims"]
        ref = np.asarray(c["ref"], np.float64)
        row = dict(name=name, neurons=c["n"], dims=dims, steps=steps)
        outs = {}
        for tag in ("sw", "hw"):
            key = "%s/%s" % (name, tag)
            if key not in dumps:
                row[tag] = None
                continue
            d = dumps[key]
            assert (d["steps"], d["in_dims"], d["out_dims"]) == (steps, dims, dims), key + ": shape differs from the Nengo run"
            got = base.bits_to_float32(d["outputs"].ravel()).reshape(steps, dims)
            inp_ok = np.array_equal(d["inputs"], base.float32_to_bits(c["x"].astype(np.float32).ravel()).reshape(steps, dims))
            err = np.abs(got.astype(np.float64) - ref)
            row[tag] = dict(max_err=float(err.max()), over=int((err > TOL).sum()), finite=bool(np.isfinite(got).all()),
                            input_ok=inp_ok)
            outs[tag] = got
            ok &= inp_ok and row[tag]["finite"] and row[tag]["over"] == 0
        if "sw" not in outs:
            ok = False
            row["error"] = "no software dump"
        if "hw" in outs and "sw" in outs:
            row["hw_vs_sw"] = float(np.abs(outs["hw"].astype(np.float64) - outs["sw"]).max())
            ok &= row["hw_vs_sw"] <= TOL
        elif c["n"] <= 32 and dims <= 128:
            ok = False
            row["error"] = "the core should have run this network but there is no hw dump"
        rows.append(row)
    return rows, ok


def table(rows):
    out = ["| network | neurons x dims | steps | software vs Nengo | hardware vs Nengo | hardware vs software | verdict |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        def cell(t):
            if r.get(t) is None:
                return "-"
            return "%.2e%s" % (r[t]["max_err"], "" if r[t]["over"] == 0 else " (%d over)" % r[t]["over"])
        bad = r.get("error") or any(r.get(t) and (r[t]["over"] or not r[t]["finite"] or not r[t]["input_ok"]) for t in ("sw", "hw")) \
            or r.get("hw_vs_sw", 0) > TOL
        out.append("| %s | %d x %d | %d | %s | %s | %s | **%s** |" % (
            r["name"], r["neurons"], r["dims"], r["steps"], cell("sw"), cell("hw"),
            "-" if "hw_vs_sw" not in r else "%.2e" % r["hw_vs_sw"], "FAIL" if bad else "PASS"))
    return "\n".join(out)


def fake_uart_log(cases, corrupt=False):
    """What a perfect board would print (float32 of Nengo's own output), optionally with one wrong value."""
    lines = []
    for c in cases:
        for tag in ("sw", "hw"):
            if tag == "hw" and (c["n"] > 32 or c["dims"] > 128):
                continue
            out = np.asarray(c["ref"], np.float32).copy()
            if corrupt and tag == "hw" and c["name"].endswith("two_neurons"):
                out[3, 0] += 0.01
            lines.append("DUMP_BEGIN %s/%s %d %d %d\r" % (c["name"], tag, c["steps"], c["dims"], c["dims"]))
            for s in range(c["steps"]):
                inp = base.float32_to_bits(c["x"][s].astype(np.float32))
                o = base.float32_to_bits(out[s])
                lines.append("S %d %s %s\r" % (s, " ".join("%x" % v for v in inp), " ".join("%x" % v for v in o)))
            lines.append("DUMP_END %s/%s\r" % (c["name"], tag))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("uart_log", nargs="?")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "board_results.md"))
    args = ap.parse_args()
    cases = mrd.build_device_cases(fuse=True)
    if args.selftest:
        results = []
        for corrupt in (False, True):
            path = os.path.join(tempfile.mkdtemp(), "fake_uart.txt")
            open(path, "w").write(fake_uart_log(cases, corrupt))
            rows, ok = check(base.parse_uart_log(path), cases)
            print("selftest, %s log -> %s" % ("corrupted" if corrupt else "perfect", "PASS" if ok else "FAIL"))
            results.append(ok)
        good = results == [True, False]
        print("SELFTEST:", "OK (the checker passes a perfect log and rejects a corrupted one)" if good else "BROKEN")
        sys.exit(0 if good else 1)
    if not args.uart_log:
        ap.error("give a UART log or --selftest")
    dumps = base.parse_uart_log(args.uart_log)
    rows, ok = check(dumps, cases)
    text = "# Board results (from %s)\n\n%s\n" % (os.path.basename(args.uart_log), table(rows))
    open(args.out, "w").write(text)
    print(text)
    print("OVERALL:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
