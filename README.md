# Cryptonite — neural-network inference on the ESP32 RSA/MPI accelerator

Keyword-spotting networks (10 int8 models) run as big-integer multiplies on the ESP32's RSA/MPI unit (Kronecker/polynomial packing), measured on a real
board against an optimised int8 CPU kernel. This repo holds the inference engine, the packed-multiply executor, a direct register driver for the accelerator,
the on-board benchmark harness, and the results. Every packed result is checked bit for bit against a CPU/numpy reference.

## Results at a glance (end-to-end inference, ESP32-D0WD-V3 @ 240 MHz)

| RSA path | all 10 models, summed | vs optimised CPU |
|---|---|---|
| unoptimised (mbedtls API, per-call I/O) | 171 s | 0.09x |
| + direct limb I/O (no copies) | 102 s (1.67x) | 0.14x |
| + direct register driver | 63 s (2.70x) | 0.23x |
| + overlap CPU work with the multiply | **44 s (3.93x)** | 0.33x (best model 0.47x) |

Not faster than the CPU kernel yet; details, per-model numbers and caveats in [`results/OPTIMIZATION.md`](results/OPTIMIZATION.md). Baseline report: [`results/REPORT.md`](results/REPORT.md).

## Layout

```
inputs/                benchmark inputs: manifest, 240-clip diverse board subset, features   (see inputs/README.md)
benchmark/
  common/              model zoo definitions, training-identical MFCC front end
  inputs_tools/        build_inputs.py  (official test set -> inputs/)
  export/              int8 quantiser + bit-exact numpy executor + blob writer; artifacts/ (per-model json, sim outputs)
  firmware/src/        kws_engine   int8 kernels (naive + optimised) and the op-list executor
                       rsa_bench    packed layers on the MPI unit: planner, per-layer study, end-to-end kernel, optimisation switches (RSA_OPT)
                       mpi_hw.h     direct driver for the multiplier registers (async start / wait / read)
                       main         serial protocol (see header comment)
  host/                run_cpu.py, run_rsa.py, run_rsa_e2e.py, run_rsa_opt.py, board.py   (run on the machine the ESP32 is plugged into)
  analysis/            make_table.py, make_report.py, plot_rsa_packing.py, plot_rsa_e2e.py, plot_rsa_opt.py, make_rsa_opt_report.py
  run_all.sh           CPU baseline + accuracy, then the RSA study
  run_rsa_e2e.sh       end-to-end RSA inference          run_rsa_opt.sh   optimisation study (every switch combination, all models)
results/
  raw/                 CSVs straight from the board
  tables/              derived tables (.csv + .md)
  figures/             plots (master_table, rsa_packing_*, rsa_opt_*)
  REPORT.md            baseline report            OPTIMIZATION.md   RSA optimisation study
```

## Reproduce

```
pip install -r requirements.txt
# build, flash, run (on the Pi with the ESP32; each script takes the shared board lock)
./benchmark/run_all.sh            # CPU baseline + accuracy, RSA study
./benchmark/run_rsa_e2e.sh        # end-to-end RSA inference
./benchmark/run_rsa_opt.sh        # optimisation study (about 1 h; RESUME=1 SKIP_FLASH=1 to continue)
# tables and figures
PYTHONPATH=.cache/pylib python3 benchmark/analysis/make_table.py && PYTHONPATH=.cache/pylib python3 benchmark/analysis/make_report.py
PYTHONPATH=.cache/pylib python3 benchmark/analysis/plot_rsa_packing.py
PYTHONPATH=.cache/pylib python3 benchmark/analysis/plot_rsa_opt.py && PYTHONPATH=.cache/pylib python3 benchmark/analysis/make_rsa_opt_report.py
```

Firmware only: `cd benchmark/firmware && pio run` (build) / `pio run -t upload` (flash). Serial commands are documented at the top of `src/main.cpp` and `src/rsa_bench.cpp`.
The int8 model blobs and export artifacts are checked in; regenerating them needs the trained checkpoints and `benchmark/export/export_all.py`.

## Not measured

**Power / energy.** The test board has no current sensor attached, so no energy numbers exist yet. Everything else (latency, accuracy, bit-exactness) is measured on the board.

## Known limits of these numbers

* CPU kernels are portable C (about 30-55 ns/MAC); the original ESP32 has no SIMD. Hand-written MAC16 assembly could be faster, which would widen the gap to the RSA path.
* Pre-built weight operands do not help: packed operands are ~10x the size of the raw weights and only a few layers fit in RAM.
* The direct driver reads the product with plain loads, which is valid because only one core uses the unit (verified exact; the stock mbedtls path stalls the other core on every read).
* Where the planner needs synthetic data (RSA layer study at 4/2-bit) the models are not trained at those widths: those results show speed and bit-exactness, not accuracy.
* int8 is post-training quantisation; res8-narrow loses about 1.9 points versus fp32.
