| mask | variant | total_s | speedup_vs_baseline | vs_cpu_opt | bit_exact |
|---|---|---|---|---|---|
| 0 | starting point (mbedtls API) | 171.38 | 1.00 | 0.09 | 10/10 |
| 1 | + direct limb I/O | 102.49 | 1.67 | 0.14 | 10/10 |
| 8 | + direct register driver | 63.37 | 2.70 | 0.23 | 10/10 |
| 24 | + overlap | 43.68 | 3.92 | 0.33 | 10/10 |
