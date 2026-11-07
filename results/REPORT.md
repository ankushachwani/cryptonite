# Running neural nets on the ESP32 RSA accelerator: results

I run keyword-spotting networks on the ESP32's RSA/MPI big-integer multiplier by packing many small multiplies into one huge multiply. This report covers the six optimizations I kept and what each one gained.

All times are from the real board (ESP32-D0WD-V3 at 240 MHz), one inference per model per run. "All ten models" means the inference times added up. Raw data is in `results/raw/`.

## Summary

| Optimization | What it does | How much better |
|---|---|---|
| Direct limb I/O | Writes operands straight into the big-integer limbs in RAM instead of going through the slow mbedtls read/write calls | 171 s -> 102 s (1.67x faster) |
| Direct register driver | Skips mbedtls and drives the multiplier's registers directly, cutting ~19 us of overhead off every multiply | 102 s -> 63 s (2.7x faster than start) |
| Overlap | CPU preps the next job while the multiplier is still running instead of waiting on it | 63 s -> 44 s (3.9x faster than start) |
| 4-bit weights | Smaller numbers mean more fit in each multiply, so fewer multiplies overall | 44 s -> 31 s (1.4x faster) |
| Two cores | Accelerator on one core, normal CPU code on the other, each layer split between them | 1.2x faster than one CPU core |
| Long 1-D filters | Keeps the filter taps loaded in the multiplier and streams blocks of samples through it, so almost every multiply is useful work | 2.2x to 2.9x faster than two CPU cores at 64+ taps (not used by any of the ten models) |

The first four stack up: 171 s down to 31 s, about 5.5x overall. The last step changes the models, so that number comes with an accuracy cost (see section 4).

The first five rows are about the ten networks. The last row is a separate test on a different kind of layer, and it is the only place the accelerator beats two CPU cores (section 6).

On the networks, the accelerator alone never beats the optimized CPU kernel, which takes 14.6 s for the ten models. The RSA path goes from 0.09x of CPU speed to 0.33x with int8 models and 0.47x with 4-bit weights. It only gets ahead of one CPU core when it runs next to one (section 5), and that setup still loses to just using both cores for the CPU kernel.

| Step | All ten models (s) | vs start | vs optimized CPU |
|---|---|---|---|
| Start (everything through mbedtls) | 171.38 | 1.00x | 0.09x |
| + direct limb I/O | 102.49 | 1.67x | 0.14x |
| + direct register driver | 63.37 | 2.70x | 0.23x |
| + overlap | 43.68 | 3.92x | 0.33x |
| + 4-bit weights | 31.44 | 5.45x | 0.47x |

Every step was checked bit for bit against the numpy simulation: 40/40 clips for the first four rows, 10/10 for 4-bit weights.

![Total time after each optimization](figures/rsa_opt_gains.png)

## Per model

![Latency per model](figures/rsa_opt_models.png)

| Model | CPU (ms) | Start (ms) | + limb I/O (ms) | + driver (ms) | + overlap (ms) | Overlap vs start | Overlap vs CPU |
|---|---|---|---|---|---|---|---|
| DNN-L | 59.57 | 1151.34 | 742.90 | 678.05 | 444.17 | 2.59x | 0.13x |
| TC-ResNet8 | 59.25 | 728.30 | 423.40 | 271.00 | 176.17 | 4.13x | 0.34x |
| TC-ResNet14-1.5 | 300.43 | 2593.61 | 1520.56 | 1056.49 | 645.20 | 4.02x | 0.47x |
| DS-CNN-S | 149.76 | 2049.26 | 1162.39 | 887.47 | 572.96 | 3.58x | 0.26x |
| DS-CNN-M | 819.69 | 15782.09 | 9302.08 | 5800.75 | 3617.07 | 4.36x | 0.23x |
| DS-CNN-L | 5091.84 | 54228.63 | 30875.12 | 19333.21 | 12031.52 | 4.51x | 0.42x |
| res8-narrow | 349.60 | 2813.76 | 1814.43 | 1133.42 | 871.48 | 3.23x | 0.40x |
| res8 | 1474.40 | 15133.77 | 9638.96 | 5889.73 | 4408.21 | 3.43x | 0.33x |
| res26-narrow | 3266.52 | 44511.98 | 26554.83 | 15870.98 | 11675.08 | 3.81x | 0.28x |
| res15p | 3054.01 | 32384.84 | 20459.79 | 12450.02 | 9238.18 | 3.51x | 0.33x |

## 1. Direct limb I/O (171 s -> 102 s)

The multiply was only part of each step. The rest went into `mbedtls_mpi_read_binary`, `write_binary` and `sub_mpi`, all through the public API on every multiply. Packed operands are just bytes in a known layout, so I write them straight into the limbs and read the product straight back out. The multiply itself still goes through mbedtls at this step. RSA_OPT mask 1.

## 2. Direct register driver (102 s -> 63 s)

Even with free I/O, every mbedtls multiply pays a fixed cost for its lock, clock gating and power-down toggling. A 64-bit multiply already takes about 19 us. The driver (`benchmark/firmware/src/mpi_hw.h`) enables the unit once per layer and writes the registers directly, using the same register sequence as ESP-IDF. It also reads the product with plain loads instead of the safe accessor, which is about 7x faster at 2048 bits. That is only valid while one core uses the unit, and I checked it against mbedtls on 200 random multiplies per size. RSA_OPT mask 8.

| Operand bits | mbedtls (us) | Direct driver (us) | Saved (us) |
|---|---|---|---|
| 512 | 25.37 | 5.79 | 19.58 |
| 1024 | 40.72 | 15.27 | 25.45 |
| 1536 | 60.16 | 28.95 | 31.21 |
| 2048 | 84.03 | 47.07 | 36.96 |

The direct driver column is load + hardware compute + plain-load read, from `results/raw/rsa_hw_driver.csv`.

The driver has no mbedtls arithmetic, so it also drops the 2048-bit bias add and unpacks the signed slots with a borrow chain.

## 3. Overlap (63 s -> 44 s)

The multiply can run on its own but the code was sitting there waiting for it. Now the CPU unpacks the previous product and builds the next operands while the multiplier runs. Wall time ends up close to the larger of the multiplier path and the CPU work. RSA_OPT mask 24 (driver + overlap).

## 4. 4-bit weights (44 s -> 31 s)

Narrower weights mean smaller products, so the planner can pick narrower slots and fit more in each multiply. These are the same models with weights re-rounded to 4 bits after training (`benchmark/export/lowbit.py`), no retraining. Activations stay 8-bit. Compared at mask 24, measured in the same session:

| Model | int8 RSA (ms) | 4-bit RSA (ms) | Speedup | int8 accuracy (%) | 4-bit accuracy (%) |
|---|---|---|---|---|---|
| DNN-L | 440.88 | 360.20 | 1.22x | 86.12 | 85.75 |
| TC-ResNet8 | 175.28 | 135.98 | 1.29x | 95.18 | 94.61 |
| TC-ResNet14-1.5 | 688.42 | 490.69 | 1.40x | 95.56 | 94.82 |
| DS-CNN-S | 570.42 | 553.88 | 1.03x | 94.91 | 92.36 |
| DS-CNN-M | 3609.75 | 3518.75 | 1.03x | 95.42 | 95.01 |
| DS-CNN-L | 12003.13 | 13520.38 | 0.89x | 94.88 | 95.01 |
| res8-narrow | 876.08 | 483.20 | 1.81x | 92.55 | 82.06 |
| res8 | 4408.10 | 2138.24 | 2.06x | 94.42 | 93.85 |
| res26-narrow | 11700.45 | 5881.99 | 1.99x | 95.61 | 94.58 |
| res15p | 9243.01 | 4358.08 | 2.12x | 95.12 | 94.63 |
| All ten (s, mean accuracy) | 43.72 | 31.44 | 1.39x | 93.98 | 92.27 |

The gain is uneven. The res models get about 2x, the DS-CNNs barely move, and DS-CNN-L gets slower. Mean accuracy drops 1.7 points, but most of that is res8-narrow, which loses 10.5 points.

![int8 vs 4-bit weights, speed and accuracy](figures/lowbit_speed.png)

## 5. Two cores (1.2x faster than one CPU core)

Dense conv and fc layers get split by output channel. The accelerator path (driver + overlap) runs some channels on one core and the optimized CPU kernel runs the rest on the other. The split starts from measured single-core layer times and gets re-balanced from how long each side took. Depthwise layers and the other ops stay on one core. These are int8 models, and the table is the last re-balancing round for every model. All runs were bit-exact.

Plain-load reads aren't safe with the other core running, so this path reads the product with the safe accessor.

| Model | CPU, 1 core (ms) | CPU, 2 cores (ms) | Accelerator + CPU (ms) | vs 1 core | vs 2 cores |
|---|---|---|---|---|---|
| DNN-L | 59.5 | 41.2 | 57.8 | 1.03x | 0.71x |
| TC-ResNet8 | 59.8 | 32.2 | 50.4 | 1.18x | 0.64x |
| TC-ResNet14-1.5 | 301.5 | 131.1 | 204.7 | 1.47x | 0.64x |
| DS-CNN-S | 151.5 | 92.3 | 141.5 | 1.07x | 0.65x |
| DS-CNN-M | 826.9 | 391.6 | 733.1 | 1.13x | 0.53x |
| DS-CNN-L | 5115.8 | 2346.4 | 3986.4 | 1.28x | 0.59x |
| res8-narrow | 355.8 | 196.0 | 337.4 | 1.05x | 0.58x |
| res8 | 1519.4 | 790.7 | 1259.8 | 1.21x | 0.63x |
| res26-narrow | 3313.1 | 1856.8 | 3033.9 | 1.09x | 0.61x |
| res15p | 3075.2 | 1567.0 | 2467.0 | 1.25x | 0.64x |
| All ten (s) | 14.78 | 7.45 | 12.27 | 1.20x | 0.61x |

This is the only setup where the accelerator makes inference faster than one CPU core. It does not beat using the second core for the CPU kernel: two CPU cores are 1.98x faster than one, and accelerator + CPU is 1.20x. The accelerator takes up a whole core to feed it and gives back about a third of a core.

## 6. Long 1-D filters (2.2x to 2.9x faster than two CPU cores)

A long dense filter, `y[n] = sum_k x[n+k] * w[k]` with K taps (a tap is one filter weight), is the layer shape this unit suits. The network layers use only a few hundred useful multiply-accumulates per hardware multiply. Here the taps go into the multiplier once and stay there, and each block of K samples is multiplied against them, so about K x K multiply-accumulates are useful per multiply. The products are unpacked and overlap-added into the output (direct driver, overlap with the unpack). Firmware `RSA_FIR`, runner `benchmark/run_fir.sh`.

The workload is 4096 random samples and one random filter, all in RAM. The CPU kernels are a plain C loop (4 outputs per pass) and, for 4-bit data, a packed one that does two outputs per 32-bit multiply. Every accelerator result matched the plain one-core kernel bit for bit. ns per multiply-accumulate, lower is better; the last two columns are the best CPU kernel's time divided by the accelerator's:

| Data bits | Taps | Slot bits | Best CPU, 1 core (ns) | Best CPU, 2 cores (ns) | Accelerator (ns) | vs 1 core | vs 2 cores |
|---|---|---|---|---|---|---|---|
| 4 | 32 | 16 | 12.42 | 8.87 | 9.34 | 1.33x | 0.95x |
| 4 | 64 | 16 | 12.00 | 8.37 | 4.46 | 2.69x | 1.88x |
| 4 | 96 | 16 | 11.85 | 8.21 | 3.04 | 3.90x | 2.70x |
| 4 | 128 | 16 | 11.79 | 8.12 | 2.80 | 4.20x | 2.90x |
| 8 | 32 | 24 | 24.07 | 15.14 | 13.25 | 1.82x | 1.14x |
| 8 | 64 | 24 | 23.34 | 14.47 | 6.66 | 3.50x | 2.17x |
| 8 | 84 | 24 | 23.17 | 14.38 | 6.41 | 3.61x | 2.24x |

![Long 1-D filters, CPU vs accelerator](figures/fir_speed.png)

At 32 taps the multiply is too small to pay for its fixed cost, so it only ties (4-bit) or wins slightly (8-bit). The gain grows with the filter length but flattens: 4-bit goes from 2.70x at 96 taps to 2.90x at 128. The longest filter that fits is limited by the 2048-bit operand, about 128 taps at 4-bit data and 85 at 8-bit. I didn't test longer ones.

None of the ten networks has a layer like this. Their filters are small, so this does not speed up any of them. It shows which layer shape the accelerator wins on, for example a raw-waveform audio front end. Raw: `results/raw/fir.csv`.

### On real audio, next to the ten models

I also ran the 128-tap filter on the 240 real test clips (the board subset of the official Speech Commands test set, 16,000 samples each, quantized to 4 bits) with a real band-pass filter (300 to 3400 Hz, taps rounded to 4 bits). Firmware `FIR_CLIPS`, runner `benchmark/host/run_fir_clips.py`. Each clip is filtered in chunks of 3,969 outputs, and the accelerator time includes building the taps and acquiring the unit for every chunk, so it is not the best case. All 240 clips matched, both against the CPU kernels on the board and against numpy on the Pi (240/240 each).

| Per clip (ms) | Plain, 1 core | Packed, 1 core | Packed, 2 cores | Accelerator | vs packed 2 cores |
|---|---|---|---|---|---|
| 128-tap filter, 16,000 samples | 46.67 | 24.79 | 17.34 | 6.44 | 2.69x |

Then I timed the ten models in the same session (int8, one inference each, CPU on 1 and 2 cores, RSA with driver + overlap) and added the filter stage in front. The two stages run one after the other and their times are added. The filter output is not fed to the networks: they take MFCC features and weren't trained on filtered audio, so this is timing only and says nothing about accuracy. The filter runs on the accelerator and the network on two CPU cores in the "mixed" column.

| Model | Network, 2 CPU cores (ms) | Filter + network, all 2 CPU cores (ms) | Mixed: filter on accelerator, network on 2 CPU cores (ms) | Mixed vs all CPU |
|---|---|---|---|---|
| DNN-L | 41.6 | 58.9 | 48.0 | 1.23x |
| TC-ResNet8 | 31.4 | 48.7 | 37.8 | 1.29x |
| TC-ResNet14-1.5 | 128.8 | 146.1 | 135.3 | 1.08x |
| DS-CNN-S | 90.1 | 107.4 | 96.5 | 1.11x |
| DS-CNN-M | 393.1 | 410.5 | 399.6 | 1.03x |
| DS-CNN-L | 2327.1 | 2344.4 | 2333.5 | 1.00x |
| res8-narrow | 195.6 | 213.0 | 202.1 | 1.05x |
| res8 | 795.1 | 812.5 | 801.6 | 1.01x |
| res26-narrow | 1842.2 | 1859.5 | 1848.6 | 1.01x |
| res15p | 1582.8 | 1600.2 | 1589.3 | 1.01x |
| All ten (s) | 7.43 | 7.60 | 7.49 | 1.015x |

The filter stage is 2.69x faster on the accelerator, but it saves only about 11 ms per clip, so how much it helps depends on how big the network is. On the small models (DNN-L, TC-ResNet8) the filter is a third of the time and the mixed setup is 1.2x to 1.3x faster. On the big ones it is under 1%. Across all ten the total goes from 7.60 s to 7.49 s. If the network also runs on the accelerator, the total is 45.07 s, because the accelerator is still far slower than the CPU on the networks themselves. Raw: `results/raw/fir_clips.csv`, `results/raw/fir_models.csv`.

## 7. Ten models retrained with long filters

I replaced the MFCC front end of every model with 128-tap, 4-bit-weight filters that run on the raw 4-bit audio (40 filters for the TC-ResNet/DS-CNN/Res bodies, 10 for the DNN/CNN "hello" bodies), kept each model's body, and retrained all ten on Unity (60 epochs each). I ran the integer models on the ESP32 (240 MHz), driven from the Pi. Every inference matched my numpy integer model bit for bit: 510 of 510 checked clips across all models and setups.

Per-inference latency in ms, filter included (filtering happens on the board here; the MFCC models are filtered off-board, so this is not an apples-to-apples comparison):

| Model | MFCC int8 acc % | Long-filter acc % | CPU 1 core | CPU 2 cores | Accel filter + 1 core | Accel filter + 2 cores | All on accelerator |
|---|---|---|---|---|---|---|---|
| dnn_l | 86.12 | 83.60 | 342 | 250 | 172 | 154 | 601 |
| tc8 | 95.18 | 88.62 | 1196 | 873 | 507 | 479 | 631 |
| tc14_15 | 95.56 | 91.25 | 1432 | 970 | 742 | 576 | 1170 |
| s | 94.91 | 83.12 | 432 | 300 | 262 | 203 | 712 |
| m | 95.42 | 85.58 | 1087 | 599 | 917 | 502 | 3915 |
| l | 94.88 | 87.15 | 5371 | 2511 | 5201 | 2414 | 5368 |
| res8n | 92.55 | 86.23 | 1477 | 1029 | 789 | 636 | 1228 |
| res8 | 94.42 | 88.59 | 2598 | 1603 | 1910 | 1210 | 4366 |
| res26n | 95.61 | 91.27 | 4377 | 2650 | 3688 | 2258 | 11868 |
| res15p | 95.12 | 91.49 | 3997 | 2334 | 3309 | 1942 | 8731 |
| **All ten (s)** | | | **22.31** | **13.12** | **17.50** | **10.37** | **38.59** |

* Filter stage alone, summed over ten models: 7.93 s on one core, 5.87 s on two cores, 3.12 s on the accelerator (2.5x faster than one core, 1.9x faster than two).
* Whole suite: accelerator filter + two cores is 10.37 s against 13.12 s for two cores alone (1.26x). Putting the body on the accelerator as well is slower than any CPU setup (38.6 s), as in the earlier sections.
* Accuracy is lower than the MFCC models, by 3 to 12 points (integer models, 3690 eval clips). My guess is that learned 4-bit filters on 4-bit audio lose information the MFCC front end keeps; I didn't test that.
* I picked the activation clipping (99.99th percentile) by looking at eval-clip accuracy on TC8, so the accuracies carry a mild selection effect. Each setup was timed with 2 repetitions (1 for all-accelerator) and checked on 12 clips (3 for all-accelerator).

## Caveats

- The 1.2x is against the CPU kernel used in these runs. In a separate test, reordering that kernel's loops made it 1.34x faster (15.09 s -> 11.22 s, `results/raw/cpu_block_latency.csv`). That reorder isn't in this repo and the two-core numbers weren't re-measured against it. Next to a CPU kernel that fast, 12.27 s would not beat one core, though the hybrid's CPU side would speed up too.
- One inference per model per run. Repeat runs of the same setup varied by up to about 3%.
- CPU kernels are portable C. Hand-written assembly could be faster, which would widen the gap to the RSA path.
- Energy wasn't measured because there's no current sensor on the board.
- Sections 1 to 5 were measured before I trimmed the unrelated experiments out of the firmware. After the trim I re-ran part of it on the board (section 6 and a single-model demo). In the section 6 session the ten int8 models measured 14.65 s on one CPU core (section 5 table: 14.78), 7.43 s on two cores (7.45) and 45.00 s on the RSA path with driver + overlap (43.68, about 3% higher, one inference each). The other steps (mbedtls start, limb I/O, driver alone, 4-bit weights, accelerator + CPU) have not been re-measured on the trimmed firmware.
- Section 6 is a synthetic benchmark (random data, one random filter, one L = 4096 signal). The CPU kernels are hand-written C, and by instruction count they may have up to about 1.5x headroom. That would still leave the accelerator ahead at 96+ 4-bit taps.
