# Cryptonite: Neural Network Inference on the ESP32 RSA Accelerator

Ankush Achwani, Wyatt Beaulieu, Jim Strong (University of Massachusetts Amherst)

The ESP32's RSA peripheral multiplies integers of up to 2048 bits. Kronecker packing places many small integers in fixed-width slots of one large operand, so a single hardware multiply computes many multiply-accumulates (MACs). This repository contains the firmware, the host scripts that drive the board, the quantized models, and the raw measurements for ten keyword-spotting networks run on this accelerator.

All times and energies were measured on an ESP32-D0WD-V3 at 240 MHz. Every accelerator and two-core result matches a numpy integer simulation of the same model bit for bit.

## Results

**Original networks** (ten int8 networks from Speech Commands v0.02, one inference each, summed):

| Setup | Time (s) | Energy (J) |
|---|---|---|
| Accelerator, all multiplies through Mbed TLS | 171.38 | |
| + direct limb I/O | 102.49 | |
| + direct register driver | 63.37 | |
| + CPU work overlapped with the multiply | 43.68 | 11.92 |
| + 4-bit weights | 31.44 | |
| CPU, one core | 14.78 | 3.60 |
| CPU, two cores | 7.45 | 2.32 |
| Accelerator + CPU (two-core split) | 12.27 | 4.01 |

A 2048-bit multiply forms n² slot products, but network layers use about 2% of them (241 useful MACs per multiply). On these networks the accelerator is slower than the CPU and uses more energy.

**Long 1-D filters** use every slot product (16,384 MACs per multiply at 128 taps):

| Workload | Accelerator vs. best CPU kernel on two cores |
|---|---|
| 128-tap filter, 4-bit data, random signal | 2.90x faster |
| 128-tap band-pass filter on 240 real clips | 2.69x faster, 2.81x less energy per clip |

**Networks retrained with a 128-tap filter front end** on raw 4-bit audio (filter on the accelerator, rest on two CPU cores, vs. two CPU cores): 10.37 s vs. 13.12 s for all ten (1.26x faster) and 3.10 J vs. 3.94 J (1.27x less energy). With per-filter gain equalization, accuracy is 2.1 to 7.3 points below the MFCC versions.

Energy is for the whole board on its 3.3 V supply. Times in the first table come from one session; the energy runs use the final firmware, which is within 1% on the CPU setups and up to 5.6% slower on the accelerator steps.

## Repository layout

```
benchmark/
  firmware/          PlatformIO project (Arduino on ESP-IDF 4.4)
    src/kws_engine.*   CPU kernels and the layer runner
    src/rsa_bench.*    packed layers on the accelerator, two-core split, long filters, energy mode
    src/mpi_hw.h       direct register driver for the RSA peripheral
    src/main.cpp       serial command loop
    models/            model blobs embedded in the firmware
  host/              Python scripts that drive the board over USB serial
  export/            int8 quantizer, bit-exact numpy simulation and blob writer (qmodel.py)
    variants/          blobs, metadata and simulations per model set: int8, w4a8, raw, raw_eq, raw_noeq
  train/             long-filter models: definition, training, trained checkpoints
  common/            model definitions, MFCC front end, raw-audio input
  analysis/          summary tables from results/raw and the energy analysis
  inputs_tools/      builds inputs/ from the Speech Commands test set
  use_variant.sh     installs one model set into firmware/models
  run_*.sh           board runs (hold a lock, flash, run, log)
inputs/              benchmark clips and features
results/
  raw/               measurements as recorded from the board
  tables/            summaries computed from raw/
```

Model sets: `int8` and `w4a8` (4-bit weights) are the original MFCC networks; `raw` is the long-filter networks, `raw_eq` the same with equalized filter gains, and `raw_noeq` the matching unequalized export used as the control.

## Requirements

- An ESP32 with the RSA peripheral (tested: ESP32-D0WD-V3 DevKit, `board = esp32dev`). The host resets the board through DTR/RTS.
- A Linux host for the board (tested: Raspberry Pi 5) with `flock`, [PlatformIO](https://platformio.org/), and Python 3: `pip install -r requirements.txt`.
- Optional environment variables: `ESP32_PORT` (default `/dev/ttyUSB0`), `ESP32_LOCK` (default `/tmp/esp32.lock`), `PIO` (default `pio` on the `PATH`).

## Reproducing the results

Run everything from the repository root, on the host the ESP32 is plugged into. The run scripts write to `results/raw/`; copy it first to compare against our data. The inputs and model blobs are included, so steps 1 and 2 are optional.

**1. Inputs.** `inputs/` holds 240 clips (20 per class, at most one per speaker) from the official Speech Commands v0.02 test set, as MFCC features (`features_board_{hello,tang}.npz`) and 4-bit raw audio (`rawq4_board.npz`). `manifest.csv` marks the 1,200 calibration clips and the 3,690 evaluation clips used for accuracy. To rebuild:

```
python3 benchmark/inputs_tools/build_inputs.py --src <extracted test set>
```

**2. Models.** The long-filter checkpoints are in `benchmark/train/`. To retrain one and export the set:

```
python3 benchmark/train/train_rawtc.py --data <data> --key tc8 --epochs 60 --out benchmark/train/raw_tc8.pt
python3 benchmark/export/export_rawtc.py --data <data> --equalize --variant raw_eq
```

`<data>` holds the Speech Commands v0.02 `train/` and `test/` splits. The float checkpoints of the original MFCC networks are not included; their int8 and 4-bit blobs are.

**3. Board runs.** `run_cpu.sh` does not flash, so flash once after installing a model set. The other runners flash first unless `SKIP_FLASH=1`.

```
./benchmark/use_variant.sh int8
(cd benchmark/firmware && pio run -t upload --upload-port "${ESP32_PORT:-/dev/ttyUSB0}")
./benchmark/run_cpu.sh                                 # CPU kernel, per-layer times, accuracy
./benchmark/run_rsa_opt.sh                             # accelerator, optimization masks 0, 1, 8, 24
./benchmark/run_hybrid.sh                              # one core, two cores, two-core split

./benchmark/use_variant.sh w4a8
./benchmark/run_rsa_opt.sh --variant w4a8 --masks 24   # 4-bit weights

./benchmark/run_fir.sh                                 # long 1-D filters, random data
python3 benchmark/host/run_fir_clips.py                # 128-tap band-pass filter on the 240 clips

./benchmark/use_variant.sh raw_eq
./benchmark/run_rawtc.sh --variant raw_eq              # long-filter networks, five setups each
```

`python3 benchmark/host/rsa_cmd.py RSA_HW` checks the direct driver against Mbed TLS and prints the per-multiply times.

The optimization mask selects the accelerator path: 0 uses Mbed TLS for everything, 1 adds direct limb I/O, 8 the direct register driver, and 24 the driver with CPU work overlapped.

**4. Energy.** Power the board from the host's 3.3 V pin instead of USB and log that rail's current. On a Raspberry Pi 5, `energy_log.py` reads the power-management chip at about 270 Hz.

```
python3 benchmark/host/energy_ctl.py on_models         # arm a schedule (on, on_models or on_mfcc)
python3 benchmark/host/energy_log.py --secs 3000 --out results/raw/energy_models_trace.csv
python3 benchmark/host/energy_ctl.py start --anchor results/raw/energy_models_anchor.txt
                                                        # with USB and the 3.3 V wires both connected: reset, then pull USB
python3 benchmark/host/energy_ctl.py report --out results/raw/energy_models_timeline.txt
                                                        # after the run, with USB back: disarm and read the saved timeline
python3 benchmark/analysis/energy_measured.py --trace results/raw/energy_models_trace.csv \
    --timeline results/raw/energy_models_timeline.txt --anchor-file results/raw/energy_models_anchor.txt \
    --pi-window <a,b> --out results/tables/energy_models.csv
```

`--pi-window` is a stretch of the trace, in seconds, with the board disconnected; it gives the host's own draw, which is subtracted. The `on_mfcc` schedule needs `benchmark/firmware/src/energy_mfcc.h`, written by `benchmark/host/make_energy_header.py`.

**5. Tables.**

```
python3 benchmark/analysis/plot_rsa_opt.py    # accelerator steps and two-core split
python3 benchmark/analysis/plot_lowbit.py     # int8 vs. 4-bit weights
python3 benchmark/analysis/plot_fir.py        # long 1-D filters
```

## Correctness

The firmware's CPU kernels, accelerator path and two-core split produce identical outputs, and each recorded run is compared with `run_int` in `benchmark/export/qmodel.py`. The `bit_exact` and `ok` columns in `results/raw/*_check.csv`, `cpu_clips_*.csv`, `hybrid_latency.csv`, `fir.csv` and `fir_clips.csv` record every check. All passed.

## Data and license

The clips in `inputs/` and the features derived from them come from the Speech Commands dataset v0.02 (P. Warden, arXiv:1804.03209, 2018), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code is released under the MIT License (see `LICENSE`).
