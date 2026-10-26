| mask | variant | total_s | speedup_vs_baseline | vs_cpu_opt | bit_exact |
|---|---|---|---|---|---|
| 0 | baseline (mbedtls API, per-call I/O) | 171.38 | 1.00 | 0.09 | 10/10 |
| 1 | + direct limb I/O | 102.49 | 1.67 | 0.14 | 10/10 |
| 2 | + pre-built weights | 170.75 | 1.00 | 0.09 | 10/10 |
| 4 | + no bias add | 165.81 | 1.03 | 0.09 | 10/10 |
| 7 | I/O + pre-built + no bias | 97.21 | 1.76 | 0.15 | 10/10 |
| 8 | + direct register driver | 63.37 | 2.70 | 0.23 | 10/10 |
| 10 | driver + pre-built | 63.17 | 2.71 | 0.23 | 10/10 |
| 24 | driver + overlap | 43.68 | 3.92 | 0.33 | 10/10 |
| 26 | driver + overlap + pre-built | 43.67 | 3.92 | 0.33 | 10/10 |
| 31 | all switches | 43.66 | 3.93 | 0.33 | 10/10 |
