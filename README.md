# Cryptonite: neural nets on the ESP32 RSA accelerator

Runs 10 keyword-spotting networks on the ESP32's RSA/MPI big-integer multiplier by packing many small multiplies into one huge multiply. Everything is measured on a real board against an optimized int8 CPU kernel, and every packed result is checked bit for bit against a numpy reference.

## Results (all 10 models added up, ESP32-D0WD-V3 at 240 MHz)

| Optimization | What it does | How much better |
|---|---|---|
| Direct limb I/O | Writes operands straight into the big-integer limbs in RAM instead of going through the slow mbedtls read/write calls | 171 s -> 102 s (1.67x faster) |
| Direct register driver | Skips mbedtls and drives the multiplier's registers directly, cutting ~19 us of overhead off every multiply | 102 s -> 63 s (2.7x faster than start) |
| Overlap | CPU preps the next job while the multiplier is still running instead of waiting on it | 63 s -> 44 s (3.9x faster than start) |
| 4-bit weights | Smaller numbers mean more fit in each multiply, so fewer multiplies overall | 44 s -> 31 s (1.4x faster) |
| Two cores | Accelerator on one core, normal CPU code on the other, each layer split between them | 1.2x faster than one CPU core |
| Long 1-D filters | Keeps the filter taps loaded in the multiplier and streams samples through it, so almost every multiply is useful work | 2.2x to 2.9x faster than two CPU cores at 64+ taps (on real test clips, 128 taps: 2.69x). The original ten models have no such layer, so I retrained all ten with long filters in front: the filter stage is 2.5x faster than one core and 1.9x faster than two, and the suite takes 10.4 s with the accelerator filter + two cores vs 13.1 s for two cores alone (accuracy 3 to 12 points below the MFCC versions) |

On the ten networks the accelerator alone is still slower than the optimized CPU kernel (14.6 s), and accelerator + CPU loses to two CPU cores. Long 1-D filters are the one case where it beats two CPU cores. Details and caveats are in [`results/REPORT.md`](results/REPORT.md).

## Layout

```
inputs/                benchmark inputs (see inputs/README.md)
benchmark/
  common/              model definitions, MFCC front end
  inputs_tools/        builds inputs/ from the official test set
  export/              int8 quantizer, numpy simulation, blob writer
                       lowbit.py builds the 4-bit weight models, variants/ holds the int8 and w4a8 sets
  firmware/src/        kws_engine   CPU kernels and the op-list runner
                       rsa_bench    packed layers on the accelerator, RSA_OPT switches, two-core split
                       mpi_hw.h     direct register driver
                       main         serial commands
  host/                scripts that drive the board over serial, run them on the machine it's plugged into
  analysis/            tables and figures from results/raw
  run_cpu.sh           CPU baseline and accuracy
  run_rsa_opt.sh       RSA path with each optimization
  run_hybrid.sh        two cores
  run_fir.sh           long 1-D filters (CPU vs accelerator, random data)
  run_rawtc.sh         the ten long-filter models on the board (needs use_variant.sh raw)
  host/run_fir_clips.py, host/run_fir_models.py   the same filter on real clips, then timed in front of each model
  use_variant.sh       picks which models get flashed (int8 or w4a8)
results/
  raw/                 CSVs straight from the board
  tables/, figures/    made from raw/
  REPORT.md            the write-up
```

## Reproduce

```
pip install -r requirements.txt

# on the Pi with the ESP32 attached
./benchmark/run_cpu.sh
./benchmark/run_rsa_opt.sh                          # masks 0,1,8,24 on all ten models
./benchmark/run_hybrid.sh
./benchmark/use_variant.sh w4a8
./benchmark/run_rsa_opt.sh --variant w4a8 --masks 24
./benchmark/use_variant.sh int8                     # back to int8
./benchmark/run_fir.sh                              # long 1-D filters
python3 benchmark/host/run_fir_clips.py             # on the 240 real clips (the new firmware must be flashed)
python3 benchmark/host/run_fir_models.py            # the ten models, filter stage added in front

# tables and figures
PYTHONPATH=.cache/pylib python3 benchmark/analysis/plot_rsa_opt.py
PYTHONPATH=.cache/pylib python3 benchmark/analysis/plot_lowbit.py
PYTHONPATH=.cache/pylib python3 benchmark/analysis/plot_fir.py
```

`RSA_OPT` mask: 0 start, 1 direct limb I/O, 8 direct register driver, 24 driver + overlap.

To only build the firmware: `cd benchmark/firmware && pio run`. Add `-t upload` to flash. The model blobs are checked in. Regenerating them needs the trained checkpoints and `benchmark/export/export_all.py`.
