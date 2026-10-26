# RSA/MPI accelerator: optimisation study

All numbers are measured on the ESP32-D0WD-V3 (240 MHz) through the Pi; every run is bit-exact against the numpy simulation (130/130 checked clips).
Figures: `results/figures/rsa_opt_*.png`. Tables: `results/tables/rsa_opt_*.md|csv`. Raw data: `results/raw/rsa_opt_*.csv`.

## Summary

Neural-network layers run as Kronecker-packed multiplies on the ESP32's RSA/MPI unit. Three optimisations of the data path around the multiply, each measured alone and combined:

1. **No copies:** operands are built straight into the big-integer limbs and the product is unpacked straight out of them (no `mbedtls_mpi_read_binary` / `write_binary` / `sub_mpi`, no 2048-bit bias add).
2. **Direct register driver (`mpi_hw.h`):** the multiplier is driven through its registers: operands are stored into the accelerator's memory blocks, the product is read back with plain loads. No mbedtls call, so none of its per-call lock, clock-gate and power-down work.
3. **Overlap:** the multiply is asynchronous; while it runs, the CPU unpacks the previous product and builds the operands of the next job.

Result: **3.93x faster end to end than the unoptimised RSA path** over all ten models (summed inference time 171 s -> 44 s), best model 4.51x.
Against the optimised int8 CPU kernel the RSA path went from 0.09x to 0.33x overall (0.47x on the best model). It does not beat the CPU kernel yet:
what remains is the multiply itself and the CPU-side work it is now balanced against.

![gains](figures/rsa_opt_gains.png)

| mask | variant | all 10 models (s) | vs RSA baseline | vs CPU opt | clips bit-exact |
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

Mask bits (`RSA_OPT`): 1 direct limb I/O, 2 pre-built weight operands, 4 no bias add, 8 direct register driver (implies 1 and 4), 16 overlap (needs 8).

## Per model

![models](figures/rsa_opt_models.png)

| model | CPU opt (ms) | RSA baseline (ms) | + limb I/O (ms) | + driver (ms) | all switches (ms) | vs RSA baseline | vs CPU opt |
|---|---|---|---|---|---|---|---|
| DNN-L | 59.57 | 1151.34 | 742.90 | 678.05 | 444.18 | 2.59 | 0.13 |
| TC-ResNet8 | 59.25 | 728.30 | 423.40 | 271.00 | 177.40 | 4.11 | 0.33 |
| TC-ResNet14-1.5 | 300.43 | 2593.61 | 1520.56 | 1056.49 | 645.17 | 4.02 | 0.47 |
| DS-CNN-S | 149.76 | 2049.26 | 1162.39 | 887.47 | 567.01 | 3.61 | 0.26 |
| DS-CNN-M | 819.69 | 15782.09 | 9302.08 | 5800.75 | 3604.54 | 4.38 | 0.23 |
| DS-CNN-L | 5091.84 | 54228.63 | 30875.12 | 19333.21 | 12023.41 | 4.51 | 0.42 |
| res8-narrow | 349.60 | 2813.76 | 1814.43 | 1133.42 | 872.17 | 3.23 | 0.40 |
| res8 | 1474.40 | 15133.77 | 9638.96 | 5889.73 | 4408.01 | 3.43 | 0.33 |
| res26-narrow | 3266.52 | 44511.98 | 26554.83 | 15870.98 | 11680.01 | 3.81 | 0.28 |
| res15p | 3054.01 | 32384.84 | 20459.79 | 12450.02 | 9237.93 | 3.51 | 0.33 |

## Where the time goes

![breakdown](figures/rsa_opt_breakdown.png)

Originally the multiply was only part of the time; the rest was moving data in and out through mbedtls, building weight operands and unpacking. After the copy fixes the multiply path dominated; the direct driver cut it, and overlap hides
the CPU stages behind the running multiply, so the wall time approaches the larger of the multiplier path and the CPU work.

## The direct driver (`RSA_HW`, firmware `mpi_hw.h`)

Same register sequence as ESP-IDF v4.4.7 `esp_mpi_mul_mpi_hw_op`, checked bit for bit against mbedtls (and 200 random multiplies per size for the plain-load read-out). Cost of one multiply:

| operand bits | mbedtls (us) | direct driver (us) | load (us) | hardware compute (us) | read result, safe accessor (us) | read result, plain loads (us) |
|---|---|---|---|---|---|---|
| 512.00 | 25.37 | 10.83 | 2.16 | 2.77 | 5.90 | 0.86 |
| 1024.00 | 40.72 | 25.11 | 4.07 | 9.63 | 11.41 | 1.57 |
| 1536.00 | 60.16 | 43.66 | 5.92 | 20.62 | 17.11 | 2.41 |
| 2048.00 | 84.03 | 66.87 | 7.86 | 36.11 | 22.91 | 3.10 |

The multiply is 2.3x cheaper at 512 bits (mbedtls has a ~19 us fixed cost per call) and 1.3x cheaper at 2048 bits with the safe accessor, 1.8x with plain-load read-out (47 us). The product is read with plain loads instead of
`esp_dport_access_read_buffer` (which stalls the other core on every read): valid because only one core uses the unit, and verified exact.

## Caveats

* Pre-built weight operands (bit 2) add nothing measurable: packed operands are about 10x the size of the raw weights, so only a few layers fit in RAM (`layers_prepacked` in `rsa_opt_latency.csv`). Operands in flash would need an offline packer.
* With overlap the stage times in the breakdown run concurrently; `Timers.mul` then counts only the CPU's time loading, waiting for and reading the unit.
* The planner re-measures the multiply-latency table with the direct driver, so the packing chosen can differ between mask 0 and the direct-driver masks.
* Energy was not measured (no current sensor).
* Novelty: to our knowledge no prior work drives the ESP32 RSA unit directly (asynchronously) for neural-network inference; this is from an open-web search only, not a Scholar/IEEE/ACM search.
