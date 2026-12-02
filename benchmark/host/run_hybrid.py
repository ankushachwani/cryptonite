"""Two cores on the board. Run on the host the ESP32 is plugged into, from the repo root:
    python3 benchmark/host/run_hybrid.py [--models s,tc8] [--rounds 3]

For each model it runs:
  cpu1  the optimized CPU kernel on one core (kernel 1)
  cpu2  the same kernel on two cores (kernel 4). This is the fair baseline for the hybrid
  hyb   accelerator on one core, CPU kernel on the other (kernel 3), dense layers split by output channel

The split starts from the single-core layer times in results/raw, then gets re-balanced after each round from how long each side took.
Every cpu2 and hyb run is also checked bit for bit against the numpy simulation.
Writes results/raw/hybrid_latency.csv and hybrid_layers.csv, and the split each model ran with in its last round to hybrid_split.json
(the energy mode builds it into the firmware: benchmark/host/make_energy_header.py)
"""
import argparse, csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from board import Board, kv
ORDER = ['dnn_l', 'tc8', 'tc14_15', 's', 'm', 'l', 'res8n', 'res8', 'res26n', 'res15p']
FE = {'dnn_l': 'hello', 's': 'hello', 'm': 'hello', 'l': 'hello'}
ap = argparse.ArgumentParser(); ap.add_argument('--models', default='all'); ap.add_argument('--rounds', type=int, default=3); ap.add_argument('--reps', type=int, default=1)
args = ap.parse_args(); names = ORDER if args.models == 'all' else args.models.split(',')
RAW = os.path.join(ROOT, 'results', 'raw'); ART = os.path.join(ROOT, 'benchmark', 'export', 'artifacts')
feats = {k: np.load(os.path.join(ROOT, 'inputs', f'features_board_{k}.npz')) for k in ('hello', 'tang')}
MASK = 24                                                                                   # direct driver + overlap


def quant_input(key, i):
    meta = json.load(open(os.path.join(ART, key + '.json'))); f = feats[FE.get(key, 'tang')]
    return np.clip(np.round(f['x'][i] / meta['s_in']), -127, 127).astype(np.int8).tobytes()


def append(path, rows):
    old = list(csv.DictReader(open(path))) if os.path.exists(path) else []; allrows = old + rows; keys = []
    for r in allrows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, 'w', newline='') as fh: w = csv.DictWriter(fh, fieldnames=keys, restval=''); w.writeheader(); w.writerows(allrows)


def until_ready(bd):
    while True:
        ln = bd.readline(timeout=300)
        if ln.startswith('ERR'): raise RuntimeError(ln)
        if ln.startswith('READY'): return


def cout_of(o): return int(o['out'].split('x')[-1])


def load_last(path, keep):
    out = {}
    for r in csv.DictReader(open(path)):
        if keep(r): out[(r['model'], int(r['op']))] = r              # later rows win
    return out


cpu = load_last(os.path.join(RAW, 'cpu_layers.csv'), lambda r: r['kernel'] == 'opt' and r['weights'] == 'flash')
rsa = load_last(os.path.join(RAW, 'rsa_opt_layers.csv'), lambda r: r['mask'] == str(MASK))
LAT, LAY = [os.path.join(RAW, f'hybrid_{n}.csv') for n in ('latency', 'layers')]
for f in (LAT, LAY):
    if os.path.exists(f): os.remove(f)
bd = Board(); info = bd.info(); idx = {kv(l)['key']: int(l.split()[1]) for l in info if l.startswith('MODEL')}
bd.send(f'RSA_OPT {MASK}'); bd.lines_until('END', 10)


def set_split(split):
    bd.send('SPLIT_RESET'); bd.lines_until('OK', 5)
    for li, nr in split.items():
        bd.send(f'SPLIT {li} {nr}'); bd.lines_until('OK', 5)


def run(key, kernel, split, tag):
    set_split(split)
    bd.send(f'BENCH {idx[key]} {kernel} {args.reps} 0'); until_ready(bd)
    bd.frame(quant_input(key, 0)); ls = bd.lines_until('END', 3600); b = kv(ls[0]); lay = []
    for l in ls[1:]:
        o = kv(l); o.update(model=key, kernel=kernel, round=tag, op=int(l.split()[1])); lay.append(o)
    return b['mean_us'], lay


def check(key, kernel, split):
    sim = np.load(os.path.join(ART, key + '_sim.npz')); ids = feats['hello']['id']
    set_split(split)
    bd.send(f'RUN {idx[key]} {kernel} 1'); until_ready(bd); bd.frame(quant_input(key, 0))
    while True:
        ln = bd.readline(timeout=900)
        if ln.startswith('R 0 BAD'): bd.frame(quant_input(key, 0)); continue
        if ln.startswith('R '): break
    t = ln.split(); acc = np.array([int(v) for v in t[4:]], np.int32); bd.lines_until('END', 30)
    return int(np.array_equal(acc, sim['acc'][ids[0]]))


SPLITS = {}
for key in names:
    t_cpu1, lay1 = run(key, 1, {}, 'cpu1')
    ops = [o for o in lay1 if o.get('type') in ('conv', 'fc') and o.get('dw') == 0]
    half = {o['op']: min(cout_of(o), ((cout_of(o) + 3) // 4) * 2) for o in ops}            # two CPU cores: half the channels each
    t2, lay2 = run(key, 4, half, 'cpu2'); ok2 = check(key, 4, half)
    append(LAT, [dict(model=key, kernel='cpu1', round=0, mean_us=t_cpu1, bit_exact=''), dict(model=key, kernel='cpu2', round=0, mean_us=t2, bit_exact=ok2)]); append(LAY, lay2)
    split = {}                                                                              # first split: from the single-core layer times
    for o in ops:
        cout = cout_of(o); tc = float(cpu[(key, o['op'])]['us']); r = rsa.get((key, o['op']))
        tr = float(r['us']) if r is not None and r.get('rsa') in ('1', '1.0') else 1e12
        split[o['op']] = int(round(cout * (tc / (tc + tr)) / 2) * 2)
    for rd in range(args.rounds + 1):
        SPLITS[key] = {str(k): v for k, v in split.items()}
        json.dump(SPLITS, open(os.path.join(RAW, 'hybrid_split.json'), 'w'), indent=1)
        th, layh = run(key, 3, split, 'hyb%d' % rd); okh = check(key, 3, split)
        append(LAT, [dict(model=key, kernel='hyb', round=rd, mean_us=th, bit_exact=okh)]); append(LAY, layh)
        print('%-8s cpu1 %9.1f ms | cpu2 %9.1f ms (%.2fx) | hybrid r%d %9.1f ms (%.2fx vs cpu1, %.2fx vs cpu2) bit-exact cpu2=%d hyb=%d' % (
            key, t_cpu1 / 1e3, t2 / 1e3, t_cpu1 / t2, rd, th / 1e3, t_cpu1 / th, t2 / th, ok2, okh), flush=True)
        for o in layh:                                                                      # re-balance for the next round
            if o.get('hyb') != 1: continue
            cout = cout_of(o); nr = int(o['nr']); s0, s1 = float(o['side0_us']), float(o['side1_us'])
            if nr <= 0 or cout - nr <= 0 or s0 <= 0 or s1 <= 0: continue
            r0, r1 = s0 / nr, s1 / (cout - nr); split[o['op']] = int(min(cout, max(0, round(cout * r1 / (r0 + r1) / 2) * 2)))
