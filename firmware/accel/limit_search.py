"""
Capacity limit test of the LIF accelerator core: for every MAX_DIM = 2^k (k = 0..10), find the largest NEURONS_CAPACITY
whose Vitis HLS resource estimate fits a BRAM18 budget, and keep the resource use of EVERY probe.

Each probe is a real C synthesis of the core with the two capacity #defines changed (in a scratch copy). The search per
(dims, budget) brackets the limit with a linear model, then interpolates / bisects between the largest fitting and the
smallest non-fitting neuron count until they are STEP neurons apart. Results are kept, never deleted:

    probes.csv        one row per synthesis: dims, neurons, BRAM18/DSP/FF/LUT, % of the device, Fmax, status, time
    reports/          the HLS report of every probe (n<neurons>_d<dims>.rpt, plus the loop/latency summary)
    summary.csv       per (dims, budget): the largest neuron count that fits, its resources, the first one that does not
    RESULTS.md        the same as readable tables

Resumable: probes already in probes.csv are not synthesized again. Run on the VM from the folder holding lif_accel.cpp and
run_cap.tcl:   nice -n 5 python3 limit_search.py            (SYNTH_FAKE=1 uses a made-up resource model, to test the search)
"""
import concurrent.futures as cf
import csv
import os
import re
import shutil
import subprocess
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "lif_accel.cpp")
TCL = os.path.join(ROOT, "run_cap.tcl")
PROBES = os.path.join(ROOT, "probes.csv")
SUMMARY = os.path.join(ROOT, "summary.csv")
MD = os.path.join(ROOT, "RESULTS.md")
REPORTS = os.path.join(ROOT, "reports")
WORK = os.path.join(ROOT, "work")

DEVICE = dict(bram18=432, dsp=360, ff=141120, lut=70560)       # XCZU3EG
# the rest of today's design uses up to ~50 BRAM18, so 382 is the hard ceiling for the core; 216 is half the device
BUDGETS = [("comfortable_216", 216), ("hard_382", 382)]
DIMS = [2 ** k for k in range(0, 11)]
STEP = 8                    # neuron counts are multiples of 8
NMAX = 65536                # do not search above this
MAX_PROBES = 18             # per (dims, budget)
WORKERS = 4
FAKE = os.environ.get("SYNTH_FAKE") == "1"
FIELDS = ["dims", "neurons", "product", "bram18", "dsp", "ff", "lut", "fmax_mhz", "bram_pct", "dsp_pct", "ff_pct",
          "lut_pct", "status", "seconds"]

lock = threading.Lock()
cache = {}                  # (n, d) -> row dict


def log(msg):
    line = "%s  %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)


def load_cache():
    if not os.path.exists(PROBES):
        with open(PROBES, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()
        return
    for row in csv.DictReader(open(PROBES)):
        cache[(int(row["neurons"]), int(row["dims"]))] = row


def env_for_hls():
    env = dict(os.environ, DISPLAY=":0")
    try:
        xa = [f for f in os.listdir("/run/user/1000") if f.startswith(".mutter-Xwaylandauth.")]
        env["XAUTHORITY"] = "/run/user/1000/" + xa[0]
    except OSError:
        pass
    return env


def fake_totals(n, d):
    """Stand-in resource model for testing the search logic: BRAM steps up like real memories do."""
    bram = 46 + 0.0053 * n * d + 0.0137 * n
    bram = int(-(-bram // 4) * 4)                   # whole groups of 4, a step function
    return dict(bram18=bram, dsp=66, ff=23500, lut=23000, fmax=132.0 if d >= 8 else 91.8)


def synth(n, d):
    """One probe. Returns the row dict (status 'ok' or 'FAILED: ...'); cached in memory and in probes.csv."""
    key = (n, d)
    with lock:
        if key in cache:
            return cache[key]
    t0 = time.time()
    tot, status = None, "ok"
    if FAKE:
        tot = fake_totals(n, d)
    else:
        while shutil.disk_usage(ROOT).free < 1.0e9:           # never fill the disk
            log("disk low (<1 GB free), waiting before probe n=%d d=%d" % (n, d))
            time.sleep(120)
        wd = os.path.join(WORK, "n%d_d%d" % (n, d))
        shutil.rmtree(wd, ignore_errors=True)
        os.makedirs(wd)
        s = open(SRC).read()
        assert "#define NEURONS_CAPACITY 32" in s and "#define MAX_DIM 128" in s, "unexpected core source"
        s = s.replace("#define NEURONS_CAPACITY 32", "#define NEURONS_CAPACITY %d" % n)
        s = s.replace("#define MAX_DIM 128", "#define MAX_DIM %d" % d)
        open(os.path.join(wd, "core.cpp"), "w").write(s)
        env = dict(env_for_hls(), TFILE=os.path.join(wd, "core.cpp"), TNAME="proj")
        cmd = ("source /xilinx/Vitis_HLS/2022.2/settings64.sh >/dev/null 2>&1; cd %s; "
               "timeout 3000 vitis_hls -f %s > log.txt 2>&1" % (wd, TCL))
        subprocess.run(["bash", "-c", cmd], env=env)
        rpt = os.path.join(wd, "proj/sol/syn/report/lif_accel_csynth.rpt")
        logtxt = open(os.path.join(wd, "log.txt")).read()
        if os.path.exists(rpt):
            for line in open(rpt):
                if line.startswith("|Total  "):
                    f = [x.strip() for x in line.split("|")]
                    tot = dict(bram18=int(f[2]), dsp=int(f[3]), ff=int(f[4]), lut=int(f[5]))
                    break
            m = re.findall(r"Estimated Fmax: ([0-9.]+)", logtxt)
            if tot:
                tot["fmax"] = float(m[-1]) if m else 0.0
            os.makedirs(REPORTS, exist_ok=True)
            for src_name, dst in (("lif_accel_csynth.rpt", "n%d_d%d.rpt"), ("csynth.rpt", "n%d_d%d_summary.rpt")):
                p = os.path.join(wd, "proj/sol/syn/report", src_name)
                if os.path.exists(p):
                    shutil.copy(p, os.path.join(REPORTS, dst % (n, d)))
        if tot is None:
            err = next((l for l in logtxt.splitlines() if "ERROR" in l), "no report")[:100].replace(",", ";")
            status = "FAILED: " + err
        shutil.rmtree(wd, ignore_errors=True)
    row = dict(dims=d, neurons=n, product=n * d, status=status, seconds=int(time.time() - t0))
    if tot:
        row.update(bram18=tot["bram18"], dsp=tot["dsp"], ff=tot["ff"], lut=tot["lut"], fmax_mhz=tot["fmax"])
        for k in ("bram18", "dsp", "ff", "lut"):
            row[k + "_pct"] = "%.1f" % (100.0 * tot[k] / DEVICE[k])
        row["bram_pct"] = row.pop("bram18_pct")
    with lock:
        cache[key] = row
        with open(PROBES, "a", newline="") as fh:
            csv.DictWriter(fh, FIELDS, extrasaction="ignore", restval="").writerow(row)
    log("probe dims=%-5d neurons=%-6d -> %s" % (d, n, ("BRAM18 %s LUT %s DSP %s Fmax %s (%ss)" % (
        row.get("bram18"), row.get("lut"), row.get("dsp"), row.get("fmax_mhz"), row["seconds"])) if tot else status))
    return row


def fits(row, budget):
    return row["status"] == "ok" and int(row["bram18"]) <= budget


def find_max(d, budget):
    """Largest n (multiple of STEP, <= NMAX) with BRAM18 <= budget. Returns (best_row, first_failing_row, note)."""
    base = 46.0
    n = int((budget - base) / (5.3e-3 * d + 0.0137)) // STEP * STEP
    n = max(STEP, min(NMAX, n))
    lo = hi = None                                  # (n, bram) of the largest fitting / smallest non-fitting probe
    for it in range(MAX_PROBES):
        r = synth(n, d)
        if r["status"] != "ok":
            return None, None, r["status"]
        b = int(r["bram18"])
        if b <= budget:
            lo = (n, b) if lo is None or n > lo[0] else lo
        else:
            hi = (n, b) if hi is None or n < hi[0] else hi
        if lo and hi:
            if hi[0] - lo[0] <= STEP:
                break
            if it < 4 and hi[1] != lo[1]:           # interpolate first, then bisect (BRAM is a step function)
                nn = lo[0] + int((budget - lo[1]) / (hi[1] - lo[1]) * (hi[0] - lo[0]))
            else:
                nn = (lo[0] + hi[0]) // 2
            nn = nn // STEP * STEP
            n = min(max(nn, lo[0] + STEP), hi[0] - STEP)
        elif lo:                                    # everything fits so far: go up
            if lo[0] >= NMAX:
                break
            slope = max((lo[1] - base) / lo[0], 1e-6)
            n = min(NMAX, max(int((budget - base) / slope) // STEP * STEP, lo[0] + STEP))
            if n == lo[0]:
                break
        else:                                       # nothing fits yet: go down
            if hi[0] <= STEP:
                break
            slope = max((hi[1] - base) / hi[0], 1e-6)
            n = max(STEP, min(int((budget - base) / slope) // STEP * STEP, hi[0] - STEP))
    best = cache.get((lo[0], d)) if lo else None
    fail = cache.get((hi[0], d)) if hi else None
    note = "reached NMAX=%d" % NMAX if (lo and not hi and lo[0] >= NMAX) else ("nothing fits" if not lo else "")
    return best, fail, note


results = {}                # (d, budget_name) -> (best, fail, note)


def write_summary():
    with lock:
        rows = sorted(results.items())
    with open(SUMMARY, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dims", "budget", "bram18_budget", "max_neurons", "product", "bram18", "bram_pct", "lut", "lut_pct",
                    "ff", "ff_pct", "dsp", "dsp_pct", "fmax_mhz", "first_failing_neurons", "first_failing_bram18", "note"])
        for (d, name), (best, fail, note) in rows:
            b = dict(BUDGETS)[name]
            if best:
                w.writerow([d, name, b, best["neurons"], best["product"], best["bram18"], best["bram_pct"], best["lut"],
                            best["lut_pct"], best["ff"], best["ff_pct"], best["dsp"], best["dsp_pct"], best["fmax_mhz"],
                            fail["neurons"] if fail else "", fail["bram18"] if fail else "", note])
            else:
                w.writerow([d, name, b, "", "", "", "", "", "", "", "", "", "", "", "", "", note])
    with open(MD, "w") as f:
        f.write("# LIF core capacity limits (Vitis HLS estimates)\n\nGenerated %s by `limit_search.py`. Device XCZU3EG: "
                "%d BRAM18, %d LUT, %d FF, %d DSP. Every probe is in `probes.csv`, its HLS report in `reports/`.\n\n"
                % (time.strftime("%F %T"), DEVICE["bram18"], DEVICE["lut"], DEVICE["ff"], DEVICE["dsp"]))
        for name, b in BUDGETS:
            f.write("## Largest neuron capacity with BRAM18 <= %d (%.0f%% of the device)\n\n" % (b, 100.0 * b / DEVICE["bram18"]))
            f.write("| dims (MAX_DIM) | max neurons | neurons x dims | BRAM18 | LUT | FF | DSP | Fmax MHz | first failing (neurons: BRAM18) |\n"
                    "|---|---|---|---|---|---|---|---|---|\n")
            for d in DIMS:
                if (d, name) not in results:
                    f.write("| %d | (not done yet) | | | | | | | |\n" % d)
                    continue
                best, fail, note = results[(d, name)]
                if not best:
                    f.write("| %d | none (%s) | | | | | | | |\n" % (d, note))
                    continue
                f.write("| %d | **%d**%s | %d | %s (%s%%) | %s (%s%%) | %s (%s%%) | %s (%s%%) | %s%s | %s |\n" % (
                    d, best["neurons"], " (cap)" if "NMAX" in note else "", best["product"], best["bram18"], best["bram_pct"],
                    best["lut"], best["lut_pct"], best["ff"], best["ff_pct"], best["dsp"], best["dsp_pct"],
                    best["fmax_mhz"], "" if float(best["fmax_mhz"]) >= 100 else " (<100: would not meet the 10 ns clock)",
                    "%s: %s" % (fail["neurons"], fail["bram18"]) if fail else "-"))
            f.write("\n")


def work_dims(d):
    for name, b in BUDGETS:
        log("== dims=%d budget %s (BRAM18 <= %d)" % (d, name, b))
        res = find_max(d, b)
        with lock:
            results[(d, name)] = res
        write_summary()
        log("== dims=%d %s -> max neurons %s" % (d, name, res[0]["neurons"] if res[0] else "none (%s)" % res[2]))
    return d


if __name__ == "__main__":
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)
    load_cache()
    log("limit search starting (%s), %d probes cached" % ("FAKE model" if FAKE else "real HLS", len(cache)))
    order = sorted(DIMS)                    # tiny dims first: they reach the biggest (slowest) neuron counts
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(ex.map(work_dims, order))
    write_summary()
    log("DONE")
