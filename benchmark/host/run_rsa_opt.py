"""Runs the RSA path with each optimization switched on, on all ten models (firmware kernel 2 + RSA_OPT). Run on the host the ESP32 is plugged into, from the repo root:

    python3 benchmark/host/run_rsa_opt.py                                 # int8 models, masks 0,1,8,24
    python3 benchmark/host/run_rsa_opt.py --models s,tc8 --masks 0,24 --resume
    python3 benchmark/host/run_rsa_opt.py --variant w4a8 --masks 24       # after use_variant.sh w4a8 and a reflash

RSA_OPT mask:  0 starting point (everything through mbedtls)    1 direct limb I/O    8 direct register driver    24 driver + overlap
For each (mask, model) it times one inference after a warm-up, saves the per-stage breakdown, and checks one clip against the numpy simulation.
Writes results/raw/rsa_opt_latency.csv, rsa_opt_layers.csv, rsa_opt_check.csv (rsa_opt_<variant>_*.csv with --variant)
"""
import argparse, csv, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from board import Board, kv

ORDER = ['dnn_l', 'tc8', 'tc14_15', 's', 'm', 'l', 'res8n', 'res8', 'res26n', 'res15p']
FE = {'dnn_l': 'hello', 's': 'hello', 'm': 'hello', 'l': 'hello'}      # everything else: tang
p = argparse.ArgumentParser()
p.add_argument('--models', default='all'); p.add_argument('--masks', default='0,1,8,24')
p.add_argument('--variant', default='', help='model set under benchmark/export/variants/ (int8, w4a8), flash it with use_variant.sh first. Results get a _<variant> suffix')
p.add_argument('--reps', type=int, default=1); p.add_argument('--clips', type=int, default=1); p.add_argument('--resume', action='store_true')
args = p.parse_args()
names = ORDER if args.models == 'all' else args.models.split(',')
RAW = os.path.join(ROOT, 'results', 'raw'); os.makedirs(RAW, exist_ok=True)
ART = os.path.join(ROOT, 'benchmark', 'export', 'variants', args.variant) if args.variant else os.path.join(ROOT, 'benchmark', 'export', 'artifacts'); INP = os.path.join(ROOT, 'inputs')
SUF = '_' + args.variant if args.variant else ''
feats = {k: np.load(os.path.join(INP, f'features_board_{k}.npz')) for k in ('hello', 'tang')}

def quant_input(key, i):
    meta = json.load(open(os.path.join(ART, key + '.json'))); f = feats[FE.get(key, 'tang')]
    return np.clip(np.round(f['x'][i] / meta['s_in']), -127, 127).astype(np.int8).tobytes()

def append(path, rows):
    if not rows: return
    old = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    allrows = old + rows; keys = []
    for r in allrows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=''); w.writeheader(); w.writerows(allrows)

def until_ready(bd):
    plan_ms = None
    while True:
        ln = bd.readline(timeout=300)
        if ln.startswith('ERR'): raise RuntimeError(ln)
        if ln.startswith('PLAN'): plan_ms = kv(ln)['ms']
        if ln.startswith('READY'): return plan_ms

LAT, LAY, CHK = [os.path.join(RAW, f'rsa_opt{SUF}_{n}.csv') for n in ('latency', 'layers', 'check')]
done = set()
if args.resume and os.path.exists(LAT):
    for r in csv.DictReader(open(LAT)): done.add((r['model'], int(r['mask'])))
else:
    for f in (LAT, LAY, CHK):
        if os.path.exists(f): os.remove(f)
cpu_opt = {}
if os.path.exists(os.path.join(RAW, 'cpu_latency.csv')):
    for r in csv.DictReader(open(os.path.join(RAW, 'cpu_latency.csv'))):
        if r['kernel'] == 'opt' and r['weights'] == 'flash': cpu_opt[r['model']] = float(r['mean_us'])

bd = Board(); info = bd.info()
idx = {kv(l)['key']: int(l.split()[1]) for l in info if l.startswith('MODEL')}
for mask in [int(m) for m in args.masks.split(',')]:
    bd.send(f'RSA_OPT {mask}'); bd.lines_until('END', 10)
    for key in names:
        if (key, mask) in done: continue
        t0 = time.time()
        bd.send(f'BENCH {idx[key]} 2 {args.reps} 0'); plan_ms = until_ready(bd)
        bd.frame(quant_input(key, 0)); ls = bd.lines_until('END', 3600)
        b = kv(ls[0]); lay = []
        for l in ls[1:]:
            o = kv(l); o.update(model=key, mask=mask, op=int(l.split()[1])); lay.append(o)
        rl = [o for o in lay if o.get('rsa') == 1]
        fb = sum(1 for o in rl if o.get('nmul') == 0)          # planned for the accelerator but ran on the CPU (allocation failed)
        if fb: print('WARNING %s mask %d: %d accelerator layers fell back to the CPU' % (key, mask, fb), flush=True)
        tot = {f: sum(o.get(f, 0) for o in rl) for f in ('xpack_us', 'wbuild_us', 'mul_us', 'unpack_us', 'epi_us', 'nmul')}
        base = cpu_opt.get(key)
        append(LAT, [dict(model=key, mask=mask, reps=b['reps'], macs=b['macs'], mean_us=b['mean_us'], std_us=b['std_us'], plan_ms=plan_ms, layers_rsa=len(rl),
                          cpu_opt_us=base or '', speedup_vs_cpu_opt=(base / b['mean_us']) if base else '',
                          xpack_us=tot['xpack_us'], wbuild_us=tot['wbuild_us'], mul_us=tot['mul_us'], unpack_us=tot['unpack_us'], epi_us=tot['epi_us'], nmul=tot['nmul'],
                          cpu_side_us=sum(o['us'] for o in lay if o.get('rsa') != 1))])
        append(LAY, lay)
        # check clip(s) against the numpy simulation
        sim = np.load(os.path.join(ART, key + '_sim.npz')); ids = feats['hello']['id']
        bd.send(f'RUN {idx[key]} 2 {args.clips}'); until_ready(bd); rows = []
        for i in range(args.clips):
            bd.frame(quant_input(key, i))
            while True:
                ln = bd.readline(timeout=900)
                if ln.startswith('R %d BAD' % i): bd.frame(quant_input(key, i)); continue
                if ln.startswith('R '): break
            t = ln.split(); acc = np.array([int(v) for v in t[4:]], np.int32)
            rows.append(dict(model=key, mask=mask, clip=int(ids[i]), board_pred=int(t[2]), sim_pred=int(sim['pred'][ids[i]]), bit_exact=int(np.array_equal(acc, sim['acc'][ids[i]]))))
        bd.lines_until('END', 30); append(CHK, rows)
        print('%-8s mask %d  %10.1f ms  (%.2fx CPU opt)  mul %.0f wbuild %.0f xpack %.0f unpack %.0f ms  bit-exact %d/%d  [%.0fs]' % (
            key, mask, b['mean_us'] / 1e3, (base / b['mean_us']) if base else 0, tot['mul_us'] / 1e3, tot['wbuild_us'] / 1e3, tot['xpack_us'] / 1e3, tot['unpack_us'] / 1e3,
            sum(r['bit_exact'] for r in rows), len(rows), time.time() - t0), flush=True)
