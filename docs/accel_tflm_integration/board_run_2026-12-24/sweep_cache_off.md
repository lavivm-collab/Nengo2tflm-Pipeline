# Size sweep on the board (from uart_sweep_cache_off.log)

| case | neurons x dims | steps | Nengo spikes | max abs output | sw vs Nengo | core vs Nengo | core vs sw | ms/step sw | ms/step core | speed-up | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n1_d1 | 1 x 1 | 400 | 22 | 1.01 | 1.6e-07 | 1.6e-07 | identical | 5.6 | 1.81 | 3x | **PASS** |
| n4_d1 | 4 x 1 | 400 | 97 | 0.91 | 1.7e-07 | 1.7e-07 | identical | 15.5 | 1.81 | 9x | **PASS** |
| n7_d3 | 7 x 3 | 300 | 66 | 0.85 | 1.0e-07 | 1.0e-07 | identical | 31.1 | 2.68 | 12x | **PASS** |
| n8_d2 | 8 x 2 | 300 | 102 | 1.28 | 1.5e-07 | 1.5e-07 | identical | 31.9 | 2.23 | 14x | **PASS** |
| n16_d3 | 16 x 3 | 300 | 276 | 1.00 | 1.8e-07 | 1.8e-07 | identical | 67.2 | 2.69 | 25x | **PASS** |
| n31_d5 | 31 x 5 | 250 | 394 | 0.91 | 1.5e-07 | 1.5e-07 | identical | 148.1 | 3.51 | 42x | **PASS** |
| n32_d1 | 32 x 1 | 300 | 543 | 0.84 | 1.3e-07 | 1.3e-07 | identical | 108.6 | 1.83 | 59x | **PASS** |
| n32_d2 | 32 x 2 | 250 | 423 | 0.68 | 1.2e-07 | 1.2e-07 | identical | 119.6 | 2.25 | 53x | **PASS** |
| n24_d8 | 24 x 8 | 200 | 216 | 0.81 | 1.1e-07 | 1.1e-07 | identical | 140.9 | 4.84 | 29x | **PASS** |
| n32_d16 | 32 x 16 | 150 | 261 | 0.62 | 1.2e-07 | 1.2e-07 | identical | 275.1 | 8.41 | 33x | **PASS** |
| n16_d32 | 16 x 32 | 150 | 113 | 0.65 | 1.0e-07 | 1.0e-07 | identical | 235.6 | 15.34 | 15x | **PASS** |
| n8_d64 | 8 x 64 | 120 | 51 | 0.47 | 7.3e-08 | 7.3e-08 | identical | 231.3 | 29.00 | 8x | **PASS** |
| n32_d64 | 32 x 64 | 80 | 86 | 0.42 | 5.4e-08 | 5.4e-08 | identical | 800.5 | 29.21 | 27x | **PASS** |
| n2_d128 | 2 x 128 | 60 | 7 | 0.02 | 2.3e-09 | 2.3e-09 | identical | 167.0 | 55.51 | 3x | **PASS** |
| n32_d128 | 32 x 128 | 40 | 67 | 0.20 | 2.8e-08 | 2.8e-08 | identical | 1510.4 | 56.56 | 27x | **PASS** |
| n20_d4 | 20 x 4 | 300 | 783 | 0.80 | 1.6e-07 | 1.6e-07 | identical | 91.8 | 3.09 | 30x | **PASS** |

OVERALL: PASS
