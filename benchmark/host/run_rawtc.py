"""Long-filter models on the board (variant "raw"). Run on the host the ESP32 is plugged into, from the repo root, after use_variant.sh raw and a flash:
    python3 benchmark/host/run_rawtc.py [--models all|s,tc8] [--clips 12] [--reps 2] [--resume] [--variant raw_eq]

Every model is its zoo body with the MFCC front end replaced by 4-bit-weight 128-tap filters on the raw 4-bit audio (benchmark/train/rawtc.py).
Setups:
  cpu1      everything on one CPU core (packed-lane filter kernel + optimized conv kernel)
  cpu2      everything on two CPU cores (filter split between cores, dense body layers split by output channel)
  acc+cpu1  filter on the accelerator, body on one CPU core
  acc+cpu2  filter on the accelerator, body on two CPU cores
  acc-all   filter and body layers on the accelerator (driver + overlap)
Each setup: latency of one inference (BENCH) and a bit-exact check of the accumulators of --clips real test clips against the numpy integer model.
Writes (appends per model) results/raw/rawtc_latency.csv and rawtc_check.csv (rawtc_eq_*.csv for --variant raw_eq)
"""
import argparse, csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
from board import Board, kv
ORDER = ['dnn_l', 'tc8', 'tc14_15', 's', 'm', 'l', 'res8n', 'res8', 'res26n', 'res15p']
p = argparse.ArgumentParser(); p.add_argument('--models', default='all'); p.add_argument('--clips', type=int, default=12); p.add_argument('--reps', type=int, default=2); p.add_argument('--resume', action='store_true')
p.add_argument('--variant', default='raw', help='raw, or raw_eq (equalized filters); the firmware must hold the same variant (use_variant.sh)')
args = p.parse_args(); names = ORDER if args.models == 'all' else args.models.split(',')
inp = np.load(os.path.join(ROOT, 'inputs', 'rawq4_board.npz')); VAR = os.path.join(ROOT, 'benchmark', 'export', 'variants', args.variant); RAW = os.path.join(ROOT, 'results', 'raw')
SETUPS = [('cpu1', 1, 0, None), ('cpu2', 4, 0, None), ('acc+cpu1', 1, 1, None), ('acc+cpu2', 4, 1, None), ('acc-all', 2, 1, 24)]
tag = '' if args.variant == 'raw' else '_' + args.variant[4:]                    # raw_eq -> rawtc_eq_latency.csv
LAT, CHK = os.path.join(RAW, 'rawtc%s_latency.csv' % tag), os.path.join(RAW, 'rawtc%s_check.csv' % tag)


def append(path, rows):
    old = list(csv.DictReader(open(path))) if os.path.exists(path) else []; allrows = old + rows; keys = []
    for r in allrows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, 'w', newline='') as fh: w = csv.DictWriter(fh, fieldnames=keys, restval=''); w.writeheader(); w.writerows(allrows)


def until_ready(bd):
    while True:
        ln = bd.readline(timeout=900)
        if ln.startswith('ERR'): raise RuntimeError(ln)
        if ln.startswith('READY'): return


done = set()
if args.resume and os.path.exists(LAT):
    for r in csv.DictReader(open(LAT)): done.add((r['model'], r['setup']))
else:
    for f in (LAT, CHK):
        if os.path.exists(f): os.remove(f)
bd = Board(); info = bd.info(); idx = {kv(l)['key']: int(l.split()[1]) for l in info if l.startswith('MODEL')}
for key in names:
    js = json.load(open(os.path.join(VAR, key + '.json'))); assert js.get('val_acc'), key + ': not a trained model'
    sim = np.load(os.path.join(VAR, key + '_sim.npz')); mi = idx[key]
    pick = np.linspace(0, len(inp['x']) - 1, args.clips).astype(int)
    bd.send('SPLIT_RESET'); bd.lines_until('OK', 5); bd.send('FIR_ACC 0'); bd.lines_until('END', 5); bd.send('RSA_OPT 0'); bd.lines_until('END', 10)
    bd.send(f'BENCH {mi} 1 1 0'); until_ready(bd); bd.frame(inp['x'][0].tobytes()); ls = bd.lines_until('END', 1800)
    split = {}                                                    # dense conv/fc layers of the body, split by output channel on two cores (same rule as run_hybrid.py)
    for l in ls[1:]:
        o = kv(l)
        if o.get('type') in ('conv', 'fc') and o.get('dw') == 0 and not (o.get('type') == 'conv' and o.get('kw', 0) >= 32 and o.get('in', '').endswith('x1')):
            cout = int(o['out'].split('x')[-1]); split[int(l.split()[1])] = min(cout, ((cout + 3) // 4) * 2)
    for name, kernel, acc, mask in SETUPS:
        if (key, name) in done: continue
        bd.send('SPLIT_RESET'); bd.lines_until('OK', 5)
        if kernel == 4:
            for li, nr in split.items(): bd.send(f'SPLIT {li} {nr}'); bd.lines_until('OK', 5)
        bd.send(f'FIR_ACC {acc}'); bd.lines_until('END', 5); bd.send(f'RSA_OPT {mask or 0}'); bd.lines_until('END', 10)
        reps = 1 if kernel == 2 else args.reps; nclip = min(3, len(pick)) if kernel == 2 else len(pick)
        bd.send(f'BENCH {mi} {kernel} {reps} 0'); until_ready(bd); bd.frame(inp['x'][0].tobytes()); ls = bd.lines_until('END', 3600)
        fb = sum(1 for l in ls[1:] if kv(l).get('rsa') == 1 and kv(l).get('nmul') == 0)     # planned for the accelerator but ran on the CPU
        if fb: print('WARNING %s %s: %d accelerator layers fell back to the CPU (allocation failed)' % (key, name, fb), flush=True)
        b = kv(ls[0]); fir_us = next(kv(l)['us'] for l in ls[1:] if kv(l).get('kw') == 128 and kv(l).get('type') == 'conv' and kv(l).get('in', '').endswith('x1'))
        bd.send(f'RUN {mi} {kernel} {nclip}'); until_ready(bd); ok = 0; times = []
        for j, ci in enumerate(pick[:nclip]):
            bd.frame(inp['x'][ci].tobytes())
            while True:
                ln = bd.readline(timeout=900)
                if ln.startswith(f'R {j} BAD'): bd.frame(inp['x'][ci].tobytes()); continue
                if ln.startswith('R '): break
            t = ln.split(); a = np.array([int(v) for v in t[4:]], np.int32); times.append(float(t[3]))
            ok += int(np.array_equal(a, sim['acc'][int(inp['id'][ci])]))
        bd.lines_until('END', 60)
        append(LAT, [dict(model=key, setup=name, mean_us=b['mean_us'], min_us=b['min_us'], max_us=b['max_us'], filter_us=fir_us, body_us=b['mean_us'] - fir_us, reps=reps, rsa_fallback_layers=fb)])
        append(CHK, [dict(model=key, setup=name, clips=nclip, bit_exact=ok, mean_run_us=float(np.mean(times)))])
        print('%-8s %-9s %10.1f ms (filter %9.1f, body %9.1f)  bit-exact %d/%d' % (key, name, b['mean_us'] / 1e3, fir_us / 1e3, (b['mean_us'] - fir_us) / 1e3, ok, nclip), flush=True)
