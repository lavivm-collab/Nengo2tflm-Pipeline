# Size sweep on the board (from uart_sweep_cache_on.log)

| case | neurons x dims | steps | Nengo spikes | max abs output | sw vs Nengo | core vs Nengo | core vs sw | ms/step sw | ms/step core | speed-up | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n1_d1 | 1 x 1 | 400 | 22 | 1.01 | 1.6e-07 | 1.6e-07 | identical | 0.2 | 0.09 | 2x | **PASS** |
| n4_d1 | 4 x 1 | 400 | 97 | 0.91 | 1.7e-07 | 1.7e-07 | identical | 0.5 | 0.10 | 5x | **PASS** |
| n7_d3 | 7 x 3 | 300 | 66 | 0.85 | 1.0e-07 | 1.0e-07 | identical | 0.8 | 0.12 | 7x | **PASS** |
| n8_d2 | 8 x 2 | 300 | 102 | 1.28 | 1.5e-07 | 1.5e-07 | identical | 0.9 | 0.11 | 8x | **PASS** |
| n16_d3 | 16 x 3 | 300 | 276 | 1.00 | 1.8e-07 | 1.8e-07 | identical | 1.7 | 0.12 | 14x | **PASS** |
| n31_d5 | 31 x 5 | 250 | 394 | 0.91 | 1.5e-07 | 1.5e-07 | identical | 3.7 | 0.15 | 25x | **PASS** |
| n32_d1 | 32 x 1 | 300 | 543 | 0.84 | 1.3e-07 | 1.3e-07 | identical | 2.7 | 0.10 | 27x | **PASS** |
| n32_d2 | 32 x 2 | 250 | 423 | 0.68 | 1.2e-07 | 1.2e-07 | identical | 3.0 | 0.11 | 27x | **PASS** |
| n24_d8 | 24 x 8 | 200 | 216 | 0.81 | 1.1e-07 | 1.1e-07 | identical | 3.7 | 0.18 | 20x | **PASS** |
| n32_d16 | 32 x 16 | 150 | 261 | 0.62 | 1.2e-07 | 1.2e-07 | identical | 6.9 | 0.29 | 24x | **PASS** |
| n16_d32 | 16 x 32 | 150 | 113 | 0.65 | 1.0e-07 | 1.0e-07 | identical | 6.0 | 0.47 | 13x | **PASS** |
| n8_d64 | 8 x 64 | 120 | 51 | 0.47 | 7.3e-08 | 7.3e-08 | identical | 5.9 | 0.84 | 7x | **PASS** |
| n32_d64 | 32 x 64 | 80 | 86 | 0.42 | 5.4e-08 | 5.4e-08 | identical | 20.2 | 0.90 | 22x | **PASS** |
| n2_d128 | 2 x 128 | 60 | 7 | 0.02 | 2.3e-09 | 2.3e-09 | identical | 4.2 | 1.55 | 3x | **PASS** |
| n32_d128 | 32 x 128 | 40 | 67 | 0.20 | 2.8e-08 | 2.8e-08 | identical | 38.9 | 1.77 | 22x | **PASS** |
| n20_d4 | 20 x 4 | 300 | 783 | 0.80 | 1.6e-07 | 1.6e-07 | identical | 2.5 | 0.13 | 19x | **PASS** |

OVERALL: PASS
