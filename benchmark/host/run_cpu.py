"""CPU baseline on the board: latency (naive + optimised kernels), per-layer time, and bit-exact accuracy on the
diverse input subset.  Run ON THE PI (where the ESP32 is attached), from the repo root:

    python3 benchmark/host/run_cpu.py                 # everything
    python3 benchmark/host/run_cpu.py --models s,m --skip-accuracy

Writes results/raw/cpu_latency.csv, cpu_layers.csv, cpu_clips_<model>.csv, cpu_accuracy.csv
"""
import argparse, csv, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from board import Board, kv

ORDER = ['dnn_l', 'tc8', 'tc14_15', 's', 'm', 'l', 'res8n', 'res8', 'res26n', 'res15p']
FE = {'dnn_l': 'hello', 's': 'hello', 'm': 'hello', 'l': 'hello'}      # everything else: tang
p = argparse.ArgumentParser()
p.add_argument('--models', default='all'); p.add_argument('--skip-accuracy', action='store_true'); p.add_argument('--skip-latency', action='store_true')
p.add_argument('--budget_s', type=float, default=25, help='target seconds of repeated inference per latency measurement')
p.add_argument('--n_clips', type=int, default=240); p.add_argument('--naive_clips', type=int, default=0, help='also run this many clips with the naive kernel')
args = p.parse_args()
names = ORDER if args.models == 'all' else args.models.split(',')
RAW = os.path.join(ROOT, 'results', 'raw'); os.makedirs(RAW, exist_ok=True)
ART = os.path.join(ROOT, 'benchmark', 'export', 'artifacts'); INP = os.path.join(ROOT, 'inputs')
feats = {k: np.load(os.path.join(INP, f'features_board_{k}.npz')) for k in ('hello', 'tang')}

def quant_input(key, i):
    meta = json.load(open(os.path.join(ART, key + '.json'))); f = feats[FE.get(key, 'tang')]
    x = np.clip(np.round(f['x'][i] / meta['s_in']), -127, 127).astype(np.int8)
    return x.tobytes()

def append(path, rows, header):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=header); w.writeheader() if new else None; w.writerows(rows)

bd = Board()
info = bd.info(); open(os.path.join(RAW, 'board_info.txt'), 'w').write('\n'.join(info) + '\n'); print('\n'.join(info))
models = {kv(l)['key']: kv(l) for l in info if l.startswith('MODEL')}
idx = {kv(l)['key']: int(l.split()[1]) for l in info if l.startswith('MODEL')}
LAT = ['model', 'kernel', 'weights', 'reps', 'macs', 'mean_us', 'min_us', 'max_us', 'std_us', 'ns_per_mac']
LAY = ['model', 'kernel', 'weights', 'op', 'type', 'dw', 'k', 'macs', 'in', 'out', 'kh', 'kw', 'stride', 'us', 'ns_per_mac']

if not args.skip_latency:
    for key in names:
        for kernel, ram in ((1, 0), (0, 0), (1, 1)):          # weights in flash (default) for both kernels; opt kernel again with weights copied to DRAM
            mac = models[key]['macs']; est = mac * (30e-9 if kernel else 62e-9)
            reps = int(max(3, min(200, args.budget_s / max(est, 1e-3))))
            bd.send(f'BENCH {idx[key]} {kernel} {reps} {ram}'); r0 = bd.readline()
            if r0.startswith('ERR'): print('%-8s weights do not fit in DRAM, skipped' % key); continue
            bd.frame(quant_input(key, 0))
            t0 = time.time(); ls = bd.lines_until('END', timeout=reps * est * 3 + 120)
            b = kv(ls[0]); rows = [dict(model=key, kernel='opt' if kernel else 'naive', weights='dram' if ram else 'flash', reps=reps, macs=b['macs'], mean_us=b['mean_us'], min_us=b['min_us'],
                                       max_us=b['max_us'], std_us=b['std_us'], ns_per_mac=1000 * b['mean_us'] / b['macs'])]
            append(os.path.join(RAW, 'cpu_latency.csv'), rows, LAT)
            lay = []
            for l in ls[1:]:
                o = kv(l); lay.append(dict(model=key, kernel='opt' if kernel else 'naive', weights='dram' if ram else 'flash', op=int(l.split()[1]), type=o['type'], dw=o['dw'], k=o['k'], macs=o['macs'],
                                           **{'in': o['in'], 'out': o['out']}, kh=o['kh'], kw=o['kw'], stride=o['stride'], us=o['us'], ns_per_mac=(1000 * o['us'] / o['macs']) if o['macs'] else ''))
            append(os.path.join(RAW, 'cpu_layers.csv'), lay, LAY)
            print('%-8s %-5s %-5s %4d reps  mean %10.1f us  std %6.2f us  (%.1f ns/MAC)  [%.0fs]' % (key, rows[0]['kernel'], rows[0]['weights'], reps, b['mean_us'], b['std_us'], 1000 * b['mean_us'] / b['macs'], time.time() - t0), flush=True)

if not args.skip_accuracy:
    ids = feats['hello']['id']; y = feats['hello']['y']                       # same 240 clips for both front ends
    for key in names:
        sim = np.load(os.path.join(ART, key + '_sim.npz')); n = min(args.n_clips, len(ids))
        for kernel, nn_ in ((1, n), (0, args.naive_clips)):
            if nn_ == 0: continue
            bd.send(f'RUN {idx[key]} {kernel} {nn_}'); bd.readline(); rows = []; t0 = time.time()
            for i in range(nn_):
                bd.frame(quant_input(key, i))
                while True:
                    ln = bd.readline(timeout=600)
                    if ln.startswith('R %d BAD' % i): bd.frame(quant_input(key, i)); continue
                    if ln.startswith('R '): break
                t = ln.split(); pred, us = int(t[2]), float(t[3]); acc = np.array([int(v) for v in t[4:]], np.int32)
                ref = sim['acc'][ids[i]]
                rows.append(dict(model=key, kernel='opt' if kernel else 'naive', clip=int(ids[i]), label=int(y[i]), board_pred=pred, sim_pred=int(sim['pred'][ids[i]]),
                                 bit_exact=int(np.array_equal(acc, ref)), us=us))
            bd.lines_until('END', 30)
            append(os.path.join(RAW, f'cpu_clips_{key}.csv'), rows, list(rows[0]))
            be = np.mean([r['bit_exact'] for r in rows]); ac = np.mean([r['board_pred'] == r['label'] for r in rows]); us = np.array([r['us'] for r in rows])
            print('%-8s %-5s %3d clips  bit-exact %.1f%%  board acc %.1f%%  latency mean %.1f us (min %.1f max %.1f)  [%.0fs]' % (
                key, rows[0]['kernel'], nn_, 100 * be, 100 * ac, us.mean(), us.min(), us.max(), time.time() - t0), flush=True)
