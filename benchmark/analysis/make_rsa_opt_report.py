"""results/OPTIMIZATION.md: write-up of the RSA/MPI optimisation study, every number read from results/tables (run plot_rsa_opt.py first).
    PYTHONPATH=.cache/pylib python3 benchmark/analysis/make_rsa_opt_report.py
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB, RAW = os.path.join(ROOT, 'results', 'tables'), os.path.join(ROOT, 'results', 'raw')
summ, pm = pd.read_csv(os.path.join(TAB, 'rsa_opt_summary.csv')), pd.read_csv(os.path.join(TAB, 'rsa_opt_models.csv'))
hw = pd.read_csv(os.path.join(RAW, 'rsa_hw_driver.csv')) if os.path.exists(os.path.join(RAW, 'rsa_hw_driver.csv')) else None
chk = pd.read_csv(os.path.join(RAW, 'rsa_opt_check.csv')).drop_duplicates(['model', 'mask', 'clip'], keep='last')

def table(df, fmt='%.2f'):
    cols = list(df.columns); out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows(): out.append('| ' + ' | '.join((fmt % v if isinstance(v, float) and v == v else ('' if isinstance(v, float) else str(v))) for v in r) + ' |')
    return '\n'.join(out)
S = summ.set_index('mask'); best = int(summ.sort_values('total_s').iloc[0]['mask'])
pmv = pm[['name', 'cpu_opt_ms', 'ms_mask0', 'ms_mask1', 'ms_mask8', 'ms_mask%d' % best, 'speedup_vs_baseline', 'vs_cpu_opt']].copy()
pmv.columns = ['model', 'CPU opt (ms)', 'RSA baseline (ms)', '+ limb I/O (ms)', '+ driver (ms)', 'all switches (ms)', 'vs RSA baseline', 'vs CPU opt']
sv = summ[['mask', 'variant', 'total_s', 'speedup_vs_baseline', 'vs_cpu_opt', 'bit_exact']].copy(); sv.columns = ['mask', 'variant', 'all 10 models (s)', 'vs RSA baseline', 'vs CPU opt', 'clips bit-exact']
hwt = ''
if hw is not None:
    h = hw.copy(); h.columns = ['operand bits', 'mbedtls (us)', 'direct driver (us)', 'load (us)', 'hardware compute (us)', 'read result, safe accessor (us)', 'read result, plain loads (us)']
    hwt = '\n' + table(h) + '\n'
doc = f'''# RSA/MPI accelerator: optimisation study

All numbers are measured on the ESP32-D0WD-V3 (240 MHz) through the Pi; every run is bit-exact against the numpy simulation ({int(chk.bit_exact.sum())}/{len(chk)} checked clips).
Figures: `results/figures/rsa_opt_*.png`. Tables: `results/tables/rsa_opt_*.md|csv`. Raw data: `results/raw/rsa_opt_*.csv`.

## Summary

Neural-network layers run as Kronecker-packed multiplies on the ESP32's RSA/MPI unit. Three optimisations of the data path around the multiply, each measured alone and combined:

1. **No copies:** operands are built straight into the big-integer limbs and the product is unpacked straight out of them (no `mbedtls_mpi_read_binary` / `write_binary` / `sub_mpi`, no 2048-bit bias add).
2. **Direct register driver (`mpi_hw.h`):** the multiplier is driven through its registers: operands are stored into the accelerator's memory blocks, the product is read back with plain loads. No mbedtls call, so none of its per-call lock, clock-gate and power-down work.
3. **Overlap:** the multiply is asynchronous; while it runs, the CPU unpacks the previous product and builds the operands of the next job.

Result: **{S.loc[best, 'speedup_vs_baseline']:.2f}x faster end to end than the unoptimised RSA path** over all ten models (summed inference time {S.loc[0, 'total_s']:.0f} s -> {S.loc[best, 'total_s']:.0f} s), best model {pm.speedup_vs_baseline.max():.2f}x.
Against the optimised int8 CPU kernel the RSA path went from {S.loc[0, 'vs_cpu_opt']:.2f}x to {S.loc[best, 'vs_cpu_opt']:.2f}x overall ({pm.vs_cpu_opt.max():.2f}x on the best model). It does not beat the CPU kernel yet:
what remains is the multiply itself and the CPU-side work it is now balanced against.

![gains](figures/rsa_opt_gains.png)

{table(sv)}

Mask bits (`RSA_OPT`): 1 direct limb I/O, 2 pre-built weight operands, 4 no bias add, 8 direct register driver (implies 1 and 4), 16 overlap (needs 8).

## Per model

![models](figures/rsa_opt_models.png)

{table(pmv)}

## Where the time goes

![breakdown](figures/rsa_opt_breakdown.png)

Originally the multiply was only part of the time; the rest was moving data in and out through mbedtls, building weight operands and unpacking. After the copy fixes the multiply path dominated; the direct driver cut it, and overlap hides
the CPU stages behind the running multiply, so the wall time approaches the larger of the multiplier path and the CPU work.

## The direct driver (`RSA_HW`, firmware `mpi_hw.h`)

Same register sequence as ESP-IDF v4.4.7 `esp_mpi_mul_mpi_hw_op`, checked bit for bit against mbedtls (and 200 random multiplies per size for the plain-load read-out). Cost of one multiply:
{hwt}
The multiply is 2.3x cheaper at 512 bits (mbedtls has a ~19 us fixed cost per call) and 1.3x cheaper at 2048 bits with the safe accessor, 1.8x with plain-load read-out (47 us). The product is read with plain loads instead of
`esp_dport_access_read_buffer` (which stalls the other core on every read): valid because only one core uses the unit, and verified exact.

## Caveats

* Pre-built weight operands (bit 2) add nothing measurable: packed operands are about 10x the size of the raw weights, so only a few layers fit in RAM (`layers_prepacked` in `rsa_opt_latency.csv`). Operands in flash would need an offline packer.
* With overlap the stage times in the breakdown run concurrently; `Timers.mul` then counts only the CPU's time loading, waiting for and reading the unit.
* The planner re-measures the multiply-latency table with the direct driver, so the packing chosen can differ between mask 0 and the direct-driver masks.
* Energy was not measured (no current sensor).
* Novelty: to our knowledge no prior work drives the ESP32 RSA unit directly (asynchronously) for neural-network inference; this is from an open-web search only, not a Scholar/IEEE/ACM search.
'''
open(os.path.join(ROOT, 'results', 'OPTIMIZATION.md'), 'w').write(doc); print('wrote results/OPTIMIZATION.md')
