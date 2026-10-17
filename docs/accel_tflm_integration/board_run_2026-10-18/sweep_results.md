# Size sweep on the board (from uart_sweep.log)

| case | neurons x dims | steps | Nengo spikes | max abs output | sw vs Nengo | core vs Nengo | core vs sw | ms/step sw | ms/step core | speed-up | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n1_d1 | 1 x 1 | 400 | 22 | 1.01 | 1.6e-07 | 1.6e-07 | identical | 5.5 | 1.81 | 3x | **PASS** |
| n4_d1 | 4 x 1 | 400 | 97 | 0.91 | 1.7e-07 | 1.7e-07 | identical | 15.7 | 1.81 | 9x | **PASS** |
| n7_d3 | 7 x 3 | 300 | 66 | 0.85 | 1.0e-07 | 1.0e-07 | identical | 31.6 | 2.68 | 12x | **PASS** |
| n8_d2 | 8 x 2 | 300 | 102 | 1.28 | 1.5e-07 | 1.5e-07 | identical | 32.5 | 2.23 | 15x | **PASS** |
| n16_d3 | 16 x 3 | 300 | 276 | 1.00 | 1.8e-07 | 1.8e-07 | identical | 68.5 | 2.69 | 25x | **PASS** |
| n31_d5 | 31 x 5 | 250 | 394 | 0.91 | 1.5e-07 | 1.5e-07 | identical | 150.7 | 3.51 | 43x | **PASS** |
| n32_d1 | 32 x 1 | 300 | 543 | 0.84 | 1.3e-07 | 1.3e-07 | identical | 111.3 | 1.83 | 61x | **PASS** |
| n32_d2 | 32 x 2 | 250 | 423 | 0.68 | 1.2e-07 | 1.2e-07 | identical | 122.4 | 2.25 | 54x | **PASS** |
| n24_d8 | 24 x 8 | 200 | 216 | 0.81 | 1.1e-07 | 1.1e-07 | identical | 143.0 | 4.84 | 30x | **PASS** |
| n32_d16 | 32 x 16 | 150 | 261 | 0.62 | 1.2e-07 | 1.2e-07 | identical | 277.9 | 8.41 | 33x | **PASS** |
| n16_d32 | 16 x 32 | 150 | 113 | 0.65 | 1.0e-07 | 1.0e-07 | identical | 236.9 | 15.34 | 15x | **PASS** |
| n8_d64 | 8 x 64 | 120 | 51 | 0.47 | 7.3e-08 | 7.3e-08 | identical | 231.9 | 29.00 | 8x | **PASS** |
| n32_d64 | 32 x 64 | 80 | 86 | 0.42 | 5.4e-08 | 5.4e-08 | identical | 803.3 | 29.21 | 28x | **PASS** |
| n2_d128 | 2 x 128 | 60 | 7 | 0.02 | 2.3e-09 | 2.3e-09 | identical | 167.0 | 55.51 | 3x | **PASS** |
| n32_d128 | 32 x 128 | 40 | 67 | 0.20 | 2.8e-08 | 2.8e-08 | identical | 1513.1 | 56.56 | 27x | **PASS** |
| n20_d4 | 20 x 4 | 300 | 783 | 0.80 | 1.6e-07 | 1.6e-07 | identical | 93.2 | 3.09 | 30x | **PASS** |

OVERALL: PASS
