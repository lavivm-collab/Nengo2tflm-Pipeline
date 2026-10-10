"""
Compare what the board computed (dumped over the UART) against Nengo, on the PC.

    python docs/uart_dump_vs_nengo/compare_device_to_nengo.py docs/uart_dump_vs_nengo/uart_log.txt

(run from the repo root with the project .venv; PYTHONPATH is set up below)

What it does
  1. parses the UART capture: per network, one `S <step> <input bits> <output bits>` line per
     timestep, every float as its exact 32-bit pattern in hex (see firmware/verify_app/main.cc)
  2. re-runs the same Nengo simulations the board's data was generated from
     (make_reference_data.build_device_cases - fixed seeds, so the runs are identical)
  3. checks that the input the board was fed is bit-for-bit Nengo's input, then compares the
     board's output with Nengo's output at every timestep and every output dimension
  4. writes results.md, one CSV and one plot per network next to the log, and exits non-zero if
     anything is off
"""
import argparse
import os
import re
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_reference_data as mrd   # noqa: E402  (needs the sys.path set above)

TOLERANCE = 1e-3     # same pass threshold the board applies to itself


def bits_to_float32(words):
    """Hex words (as ints) -> float32 values, reinterpreting the 32-bit patterns."""
    return np.array([struct.unpack("<f", struct.pack("<I", w))[0] for w in words], np.float32)


def float32_to_bits(values):
    return np.array([struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in values], np.uint32)


# ----------------------------------------------------------------------------------------------
# 1. UART capture -> arrays
# ----------------------------------------------------------------------------------------------
def parse_uart_log(path):
    """Returns {name: dict(in_dims, out_dims, steps, inputs (steps,in), outputs (steps,out))}."""
    cases, current = {}, None
    begin = re.compile(r"^DUMP_BEGIN (\S+) (\d+) (\d+) (\d+)\s*$")
    end = re.compile(r"^DUMP_END (\S+)\s*$")
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip("\r\n \x00")
            m = begin.match(line)
            if m:
                name, steps, ind, outd = m.group(1), *map(int, m.groups()[1:])
                current = dict(name=name, steps=steps, in_dims=ind, out_dims=outd, rows={})
                continue
            m = end.match(line)
            if m and current and m.group(1) == current["name"]:
                cases[current["name"]] = current
                current = None
                continue
            if current and line.startswith("S "):
                tok = line.split()
                want = 2 + current["in_dims"] + current["out_dims"]
                if len(tok) != want:
                    raise ValueError("%s: malformed dump line %r" % (current["name"], line))
                step = int(tok[1])
                current["rows"][step] = [int(t, 16) for t in tok[2:]]
    out = {}
    for name, c in cases.items():
        missing = [s for s in range(c["steps"]) if s not in c["rows"]]
        if missing or len(c["rows"]) != c["steps"]:
            raise ValueError("%s: dump incomplete, missing steps %s ..." % (name, missing[:5]))
        words = np.array([c["rows"][s] for s in range(c["steps"])], np.uint32)
        out[name] = dict(
            steps=c["steps"], in_dims=c["in_dims"], out_dims=c["out_dims"],
            inputs=words[:, :c["in_dims"]], outputs=words[:, c["in_dims"]:])
    if current:
        raise ValueError("%s: log ends before DUMP_END (UART capture cut off?)" % current["name"])
    return out


# ----------------------------------------------------------------------------------------------
# 2-3. compare
# ----------------------------------------------------------------------------------------------
def compare_case(dev, nengo_case):
    name = nengo_case["name"]
    steps, dims = nengo_case["steps"], nengo_case["dims"]
    assert (dev["steps"], dev["in_dims"], dev["out_dims"]) == (steps, dims, dims), \
        "%s: the dump has a different shape than the Nengo run" % name

    nengo_in = nengo_case["x"].astype(np.float32)                    # (steps, dims)
    nengo_out = np.asarray(nengo_case["ref"], np.float64)            # (steps, dims)
    dev_out = bits_to_float32(dev["outputs"].ravel()).reshape(steps, dims).astype(np.float64)

    input_matches = bool(np.array_equal(dev["inputs"], float32_to_bits(nengo_in.ravel()).reshape(steps, dims)))
    err = np.abs(dev_out - nengo_out)
    finite = bool(np.isfinite(dev_out).all())
    worst = np.unravel_index(np.argmax(err), err.shape)
    exact = int((bits_to_float32(dev["outputs"].ravel()).reshape(steps, dims)
                 == nengo_out.astype(np.float32)).sum())
    res = dict(
        name=name, steps=steps, dims=dims, neurons=nengo_case["n"],
        input_matches=input_matches, finite=finite,
        max_err=float(err.max()), mean_err=float(err.mean()), worst_step=int(worst[0]),
        worst_dim=int(worst[1]), over=int((err > TOLERANCE).sum()), exact=exact,
        total=int(err.size), nengo_min=float(nengo_out.min()), nengo_max=float(nengo_out.max()),
        nonzero=int((np.abs(nengo_out) > 1e-6).sum()),
        big=int((np.abs(nengo_out) > 0.5).sum()))
    res["ok"] = input_matches and finite and res["over"] == 0
    return res, nengo_in, nengo_out, dev_out, err


def write_csv(path, nengo_in, nengo_out, dev_out, err):
    dims = nengo_out.shape[1]
    head = (["step"] + ["input%d" % d for d in range(dims)] + ["device%d" % d for d in range(dims)]
            + ["nengo%d" % d for d in range(dims)] + ["abs_err%d" % d for d in range(dims)])
    with open(path, "w") as f:
        f.write(",".join(head) + "\n")
        for k in range(nengo_out.shape[0]):
            row = [str(k)] + ["%.9g" % v for v in nengo_in[k]] + ["%.9g" % v for v in dev_out[k]] \
                + ["%.9g" % v for v in nengo_out[k]] + ["%.3e" % v for v in err[k]]
            f.write(",".join(row) + "\n")


def write_plot(path, res, nengo_in, nengo_out, dev_out, err):
    dims = nengo_out.shape[1]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 2]))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for d in range(dims):
        axes[0].plot(nengo_out[:, d], color=colors[d], lw=3, alpha=0.35,
                     label="Nengo, output %d" % d)
        axes[0].plot(dev_out[:, d], color=colors[d], lw=1, ls="--", label="board, output %d" % d)
    axes[0].set_ylabel("filtered output")
    axes[0].set_title("%s (%d neurons, %d-D): board output vs Nengo, %d timesteps"
                      % (res["name"], res["neurons"], dims, res["steps"]))
    axes[0].legend(ncol=2, fontsize=8)
    axes[0].grid(alpha=0.3)
    floor = 1e-12
    for d in range(dims):
        axes[1].semilogy(np.maximum(err[:, d], floor), color=colors[d], lw=0.8,
                         label="|board - Nengo|, output %d" % d)
    axes[1].axhline(TOLERANCE, color="k", ls=":", label="pass threshold %.0e" % TOLERANCE)
    axes[1].set_ylabel("absolute error")
    axes[1].set_xlabel("timestep")
    axes[1].set_ylim(floor, 1e-1)
    axes[1].legend(fontsize=8, ncol=3, loc="upper right")
    axes[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_results_md(path, results, log_name):
    lines = ["# Results\n",
             "Generated by `compare_device_to_nengo.py` from `%s`. Pass threshold: "
             "|board - Nengo| <= %.0e at every value.\n" % (log_name, TOLERANCE),
             "| network | neurons | values compared | input identical | max abs error | "
             "mean abs error | values over threshold | bit-identical values | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append("| %s | %d | %d (%d steps x %d) | %s | %.2e (step %d, output %d) | %.2e | %d | "
                     "%d of %d | **%s** |" % (
                         r["name"], r["neurons"], r["total"], r["steps"], r["dims"],
                         "yes" if r["input_matches"] else "NO", r["max_err"], r["worst_step"],
                         r["worst_dim"], r["mean_err"], r["over"], r["exact"], r["total"],
                         "PASS" if r["ok"] else "FAIL"))
    lines += ["", "How much signal the comparison covered (so a pass is not just zeros matching "
              "zeros):", "",
              "| network | Nengo output range | values with abs(output) > 1e-6 | values with abs(output) > 0.5 |",
              "|---|---|---|---|"]
    for r in results:
        lines.append("| %s | [%.3f, %.3f] | %d of %d | %d of %d |" % (
            r["name"], r["nengo_min"], r["nengo_max"], r["nonzero"], r["total"], r["big"],
            r["total"]))
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("uart_log", help="raw UART capture from the board")
    ap.add_argument("--out", default=HERE, help="where to write results.md, csv/ and plots/")
    args = ap.parse_args()

    dumps = parse_uart_log(args.uart_log)
    print("UART log has %d networks: %s" % (len(dumps), ", ".join(dumps)))

    cases = mrd.build_device_cases()
    if set(dumps) != {c["name"] for c in cases}:
        sys.exit("log networks %s != Nengo networks %s" % (sorted(dumps), [c["name"] for c in cases]))

    os.makedirs(os.path.join(args.out, "csv"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "plots"), exist_ok=True)
    results = []
    for c in cases:
        res, n_in, n_out, d_out, err = compare_case(dumps[c["name"]], c)
        write_csv(os.path.join(args.out, "csv", c["name"] + "_device_vs_nengo.csv"), n_in, n_out, d_out, err)
        write_plot(os.path.join(args.out, "plots", c["name"] + ".png"), res, n_in, n_out, d_out, err)
        results.append(res)
        print("%-12s input identical: %-3s  max err %.2e  mean err %.2e  over threshold: %d/%d  "
              "bit-identical: %d/%d  -> %s" % (
                  res["name"], "yes" if res["input_matches"] else "NO", res["max_err"],
                  res["mean_err"], res["over"], res["total"], res["exact"], res["total"],
                  "PASS" if res["ok"] else "FAIL"))
    write_results_md(os.path.join(args.out, "results.md"), results, os.path.basename(args.uart_log))
    sys.exit(0 if all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()
