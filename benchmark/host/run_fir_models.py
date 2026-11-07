"""Times each of the ten models (CPU 1 core, CPU 2 cores, RSA accelerator with driver + overlap) and adds the long-filter stage measured by run_fir_clips.py
(results/raw/fir_clips.csv). Run ON THE PI from the repo root, after run_fir_clips.py:
    python3 benchmark/host/run_fir_models.py [--models s,tc8] [--reps 3]
The filter output is not fed to the model (the models take MFCC features and were not trained on it), so this is timing only, no accuracy.
Writes results/raw/fir_models.csv
"""
import argparse, csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
from board import Board, kv
ORDER = ['dnn_l', 'tc8', 'tc14_15', 's', 'm', 'l', 'res8n', 'res8', 'res26n', 'res15p']
FE = {'dnn_l': 'hello', 's': 'hello', 'm': 'hello', 'l': 'hello'}
p = argparse.ArgumentParser(); p.add_argument('--models', default='all'); p.add_argument('--reps', type=int, default=3); args = p.parse_args()
names = ORDER if args.models == 'all' else args.models.split(',')
ART = os.path.join(ROOT, 'benchmark', 'export', 'artifacts'); INP = os.path.join(ROOT, 'inputs')
feats = {k: np.load(os.path.join(INP, f'features_board_{k}.npz')) for k in ('hello', 'tang')}
def quant_input(key):
    meta = json.load(open(os.path.join(ART, key + '.json'))); f = feats[FE.get(key, 'tang')]
    return np.clip(np.round(f['x'][0] / meta['s_in']), -127, 127).astype(np.int8).tobytes()
def until_ready(bd):
    while True:
        ln = bd.readline(timeout=600)
        if ln.startswith('ERR'): raise RuntimeError(ln)
        if ln.startswith('READY'): return
fc = list(csv.DictReader(open(os.path.join(ROOT, 'results', 'raw', 'fir_clips.csv'))))
assert all(r['ok'] == '1' and r['host_ok'] == '1' for r in fc), 'filter results were not all exact'
fm = lambda k: np.mean([float(r[k]) for r in fc])
F = {'cpu1': fm('swar1_us'), 'cpu2': fm('swar2_us'), 'acc': fm('acc_us')}            # filter stage, us per clip
bd = Board(); info = bd.info(); idx = {kv(l)['key']: int(l.split()[1]) for l in info if l.startswith('MODEL')}
bd.send('SPLIT_RESET'); bd.lines_until('OK', 5)
rows = []
for key in names:
    r = {'model': key}; split = {}
    for tag, kernel, mask, reps in (('cpu1', 1, None, args.reps), ('cpu2', 4, None, args.reps), ('rsa', 2, 24, 1)):
        if mask is not None: bd.send(f'RSA_OPT {mask}'); bd.lines_until('END', 10)
        bd.send('SPLIT_RESET'); bd.lines_until('OK', 5)
        if tag == 'cpu2':                                                  # two CPU cores: half the output channels of every dense conv/fc each (same as run_hybrid.py)
            for li, nr in split.items(): bd.send(f'SPLIT {li} {nr}'); bd.lines_until('OK', 5)
        bd.send(f'BENCH {idx[key]} {kernel} {reps} 0'); until_ready(bd)
        bd.frame(quant_input(key)); ls = bd.lines_until('END', 3600); r[tag + '_us'] = kv(ls[0])['mean_us']
        if tag == 'cpu1':
            for l in ls[1:]:
                o = kv(l)
                if o.get('type') == 'conv' or o.get('type') == 'fc':
                    if o.get('dw') == 0: cout = int(o['out'].split('x')[-1]); split[int(l.split()[1])] = min(cout, ((cout + 3) // 4) * 2)
    rows.append(r); print(key, {k: round(v / 1e3, 2) for k, v in r.items() if k != 'model'}, flush=True)
for r in rows:
    r['filter_cpu1_us'], r['filter_cpu2_us'], r['filter_acc_us'] = F['cpu1'], F['cpu2'], F['acc']
    r['total_cpu2_us'] = r['cpu2_us'] + F['cpu2']                          # everything on two CPU cores
    r['total_rsa_us'] = r['rsa_us'] + F['acc']                             # everything on the accelerator path
    r['total_mixed_us'] = r['cpu2_us'] + F['acc']                          # filter on the accelerator, network on the CPU
with open(os.path.join(ROOT, 'results', 'raw', 'fir_models.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
