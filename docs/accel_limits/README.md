# How big can the LIF accelerator core be on the Ultra96-V2?

Question: for each `MAX_DIM` (the largest input/output dimension the core is built for) = 1, 2, 4, ... 1024, what is the largest
`NEURONS_CAPACITY` (neurons per ensemble) the core can have, and what does each choice cost in resources?

Method (`firmware/accel/limit_search.py`, run unattended overnight on 2026-10-13, 132 Vitis HLS C-syntheses, 3.3 h of HLS
time on 4 parallel workers): for every `MAX_DIM`, a binary search over `NEURONS_CAPACITY` (multiples of 8) for the largest
value whose **estimated BRAM18 count stays within a budget**, for two budgets:

* **comfortable**: 216 BRAM18 = 50 % of the device — what the core may use and still leave room for the rest of the design
  (which needs about 25 BRAM18 and 26k LUT) with margin;
* **hard**: 382 BRAM18 = 88 % of the device — the most that could possibly be routed.

BRAM is the only resource that scales with the capacity; LUT (17.6k–24.6k), FF (20.5k–25.3k) and DSP (63–67) are almost
constant over all 132 probes. Every probe, with all its numbers, is in [`probes.csv`](probes.csv); the per-`MAX_DIM` winners in
[`summary.csv`](summary.csv) and below. The raw HLS reports are on the VM, `~/Desktop/LiteRT_nengo/claude/limit_tests/reports`.

Caveats: these are HLS **estimates after C-synthesis**, not place-and-route numbers, and they are pessimistic for LUT, FF and
BRAM: for the built 32 x 128 core HLS estimated 22,948 LUT / 23,517 FF / 64 BRAM18 (= 32 tiles) / 66 DSP, while Vivado's own synthesis
of the same core in the user's project gave 15,705 LUT / 14,640 FF / 24 BRAM tiles / 76 DSP (DSP is the one that went up). Treat
the capacities below as conservative for BRAM (about 25 % less real use) and the limits as a lower bound. An `Fmax` below 100 MHz
means the 10 ns clock the design uses would not be met by that configuration (HLS reports 77 MHz for `MAX_DIM`=2 and 92 MHz for
`MAX_DIM`=4, an artefact of how HLS schedules the very short inner loops; `MAX_DIM` = 1 and >= 8 reach 132-134 MHz); latency
depends on the *runtime* neuron and dimension counts, not on the capacity (about 2.5 x neurons x dims + 2 x neurons cycles per
step by the HLS estimate).

What the numbers say, in short:

* The built core, 32 neurons x 128 dims, is small: HLS estimate 64 BRAM18 (15 %), 22.9k LUT, 66 DSP, 132 MHz (Vivado synthesis: 24 BRAM tiles, 15.7k LUT, 76 DSP).
* The memory spent is dominated by the three weight matrices (encoders, decoders, and the *unused* feedback decoders), so the
  capacity is limited by **neurons x dims**: about 28k at the comfortable budget and about 57–61k at the hard budget, whatever the split.
* Examples at the comfortable budget (50 % BRAM): 3072 neurons x 8 dims, 1792 x 16, 896 x 32, 512 x 64, 224 x 128, 24 x 1024.
  The old 50-neuron 2-D test network needs only a 50 x 2 core.
* A sensible general-purpose choice for SNN work with up to 16 dimensions: **`MAX_DIM` = 16, `NEURONS_CAPACITY` = 1792**
  (207 BRAM18, 23.1k LUT, 132 MHz). Dropping the unused feedback decoders would give back a third of the weight memory.

Full tables (as produced by the script):

Generated 2026-10-13 02:32:32 by `limit_search.py`. Device XCZU3EG: 432 BRAM18, 70560 LUT, 141120 FF, 360 DSP. Every probe is in `probes.csv`, its HLS report in `reports/`.

## Largest neuron capacity with BRAM18 <= 216 (50% of the device)

| dims (MAX_DIM) | max neurons | neurons x dims | BRAM18 | LUT | FF | DSP | Fmax MHz | first failing (neurons: BRAM18) |
|---|---|---|---|---|---|---|---|---|
| 1 | **8192** | 8192 | 171 (39.6%) | 17571 (24.9%) | 20530 (14.5%) | 63 (17.5%) | 134.22 | 8200: 247 |
| 2 | **6144** | 12288 | 195 (45.1%) | 22761 (32.3%) | 24050 (17.0%) | 66 (18.3%) | 77.08 (<100: would not meet the 10 ns clock) | 6152: 219 |
| 4 | **4096** | 16384 | 163 (37.7%) | 23389 (33.1%) | 25262 (17.9%) | 66 (18.3%) | 91.79 (<100: would not meet the 10 ns clock) | 4104: 243 |
| 8 | **3072** | 24576 | 211 (48.8%) | 24489 (34.7%) | 25088 (17.8%) | 66 (18.3%) | 132.0 | 3080: 235 |
| 16 | **1792** | 28672 | 207 (47.9%) | 23112 (32.8%) | 23621 (16.7%) | 66 (18.3%) | 132.0 | 1800: 219 |
| 32 | **896** | 28672 | 206 (47.7%) | 23097 (32.7%) | 23677 (16.8%) | 66 (18.3%) | 132.0 | 904: 218 |
| 64 | **512** | 32768 | 216 (50.0%) | 23062 (32.7%) | 23700 (16.8%) | 66 (18.3%) | 132.0 | 520: 254 |
| 128 | **224** | 28672 | 212 (49.1%) | 23080 (32.7%) | 23455 (16.6%) | 66 (18.3%) | 132.0 | 232: 224 |
| 256 | **112** | 28672 | 208 (48.1%) | 23139 (32.8%) | 23600 (16.7%) | 66 (18.3%) | 132.0 | 120: 220 |
| 512 | **56** | 28672 | 208 (48.1%) | 23116 (32.8%) | 23617 (16.7%) | 66 (18.3%) | 132.0 | 64: 220 |
| 1024 | **24** | 24576 | 175 (40.5%) | 23209 (32.9%) | 23437 (16.6%) | 66 (18.3%) | 132.0 | 32: 221 |

## Largest neuron capacity with BRAM18 <= 382 (88% of the device)

| dims (MAX_DIM) | max neurons | neurons x dims | BRAM18 | LUT | FF | DSP | Fmax MHz | first failing (neurons: BRAM18) |
|---|---|---|---|---|---|---|---|---|
| 1 | **16384** | 16384 | 315 (72.9%) | 17580 (24.9%) | 20551 (14.6%) | 63 (17.5%) | 134.22 | 16392: 399 |
| 2 | **14336** | 28672 | 379 (87.7%) | 22785 (32.3%) | 24075 (17.1%) | 66 (18.3%) | 77.08 (<100: would not meet the 10 ns clock) | 14344: 403 |
| 4 | **8192** | 32768 | 303 (70.1%) | 23409 (33.2%) | 25286 (17.9%) | 66 (18.3%) | 91.79 (<100: would not meet the 10 ns clock) | 8200: 391 |
| 8 | **6144** | 49152 | 375 (86.8%) | 24513 (34.7%) | 25112 (17.8%) | 66 (18.3%) | 132.0 | 6152: 423 |
| 16 | **3584** | 57344 | 379 (87.7%) | 23143 (32.8%) | 23645 (16.8%) | 66 (18.3%) | 132.0 | 3592: 403 |
| 32 | **1792** | 57344 | 362 (83.8%) | 23125 (32.8%) | 23701 (16.8%) | 66 (18.3%) | 132.0 | 1800: 386 |
| 64 | **960** | 61440 | 374 (86.6%) | 23165 (32.8%) | 23719 (16.8%) | 66 (18.3%) | 132.0 | 968: 386 |
| 128 | **480** | 61440 | 380 (88.0%) | 23107 (32.7%) | 23480 (16.6%) | 66 (18.3%) | 132.0 | 488: 392 |
| 256 | **240** | 61440 | 380 (88.0%) | 23113 (32.8%) | 23497 (16.7%) | 66 (18.3%) | 132.0 | 248: 392 |
| 512 | **120** | 61440 | 376 (87.0%) | 23176 (32.8%) | 23642 (16.8%) | 66 (18.3%) | 132.0 | 128: 392 |
| 1024 | **56** | 57344 | 353 (81.7%) | 23151 (32.8%) | 23658 (16.8%) | 66 (18.3%) | 132.0 | 64: 389 |

