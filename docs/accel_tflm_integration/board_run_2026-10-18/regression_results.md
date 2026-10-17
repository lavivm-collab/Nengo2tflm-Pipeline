# Board results (from uart_regression.log)

| network | neurons x dims | steps | software vs Nengo | hardware vs Nengo | hardware vs software | verdict |
|---|---|---|---|---|---|---|
| fused_two_neurons | 2 x 1 | 1000 | 1.83e-07 | 1.83e-07 | 0.00e+00 | **PASS** |
| fused_ens50_2d | 50 x 2 | 800 | 1.69e-07 | - | - | **PASS** |
| fused_ens32_4d | 32 x 4 | 600 | 1.46e-07 | 1.46e-07 | 0.00e+00 | **PASS** |
