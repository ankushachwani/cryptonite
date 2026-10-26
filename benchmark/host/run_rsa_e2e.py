"""End-to-end RSA inference on the board (firmware kernel 2): every conv/fc layer the planner can pack runs on the MPI accelerator
with the model's real int8 weights, unoptimised (public mbedtls API I/O, weight operands rebuilt per multiply, no CPU overlap);
unpackable layers, add, affine and gap+fc stay on the CPU. Same inputs, same protocol and same timing as run_cpu.py.
Run ON THE PI (where the ESP32 is attached), from the repo root:

    python3 benchmark/host/run_rsa_e2e.py                       # all models
    python3 benchmark/host/run_rsa_e2e.py --models s,tc8 --clip_budget_s 300

Writes results/raw/rsa_e2e_latency.csv, rsa_e2e_layers.csv, rsa_e2e_clips_<model>.csv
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
p.add_argument('--reps', type=int, default=3, help='timed inferences per latency measurement (after one warm-up)')
p.add_argument('--kernel', choices=['rsa'], default='rsa')
p.add_argument('--n_clips', type=int, default=240); p.add_argument('--clip_budget_s', type=float, default=600, help='max seconds of clip runs per model')
args = p.parse_args()
names = ORDER if args.models == 'all' else args.models.split(',')
KN, KID = args.kernel, {'rsa': 2}[args.kernel]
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
        w = csv.DictWriter(fh, fieldnames=header, extrasaction='ignore', restval=''); w.writeheader() if new else None; w.writerows(rows)

def until_ready(bd):
    plan_ms = None
    while True:
        ln = bd.readline(timeout=120)
        if ln.startswith('ERR'): raise RuntimeError(ln)
        if ln.startswith('PLAN'): plan_ms = kv(ln)['ms']
        if ln.startswith('READY'): return plan_ms

cpu_opt = {}                                    # optimised-CPU baseline from run_cpu.py, for the ratio column
if os.path.exists(os.path.join(RAW, 'cpu_latency.csv')):
    for r in csv.DictReader(open(os.path.join(RAW, 'cpu_latency.csv'))):
        if r['kernel'] == 'opt' and r['weights'] == 'flash': cpu_opt[r['model']] = float(r['mean_us'])

bd = Board()
info = bd.info(); print('\n'.join(info))
models = {kv(l)['key']: kv(l) for l in info if l.startswith('MODEL')}
idx = {kv(l)['key']: int(l.split()[1]) for l in info if l.startswith('MODEL')}
LAT = ['model', 'kernel', 'weights', 'reps', 'macs', 'mean_us', 'min_us', 'max_us', 'std_us', 'ns_per_mac', 'plan_ms', 'layers_rsa', 'layers_cpu',
       'cpu_opt_us', 'speedup_vs_cpu_opt', 'rsa_xpack_us', 'rsa_wbuild_us', 'rsa_mul_us', 'rsa_unpack_us', 'rsa_epi_us', 'rsa_nmul', 'cpu_side_us']
LAY = ['model', 'op', 'type', 'dw', 'k', 'macs', 'in', 'out', 'kh', 'kw', 'stride', 'us', 'rsa', 'sb', 'Cg', 'Lt', 'Tn', 'No', 'nmul',
       'xpack_us', 'wbuild_us', 'mul_us', 'unpack_us', 'epi_us']
est_us = {}                                     # per-inference latency, for the clip budget: this run's BENCH, else an earlier latency CSV
if os.path.exists(os.path.join(RAW, f'{KN}_e2e_latency.csv')):
    for r in csv.DictReader(open(os.path.join(RAW, f'{KN}_e2e_latency.csv'))): est_us[r['model']] = float(r['mean_us'])

if not args.skip_latency:
    for key in names:
        mac = models[key]['macs']; t0 = time.time()
        bd.send(f'BENCH {idx[key]} {KID} {args.reps} 0'); plan_ms = until_ready(bd)
        bd.frame(quant_input(key, 0))
        ls = bd.lines_until('END', timeout=(args.reps + 1) * mac * 5e-6 + 600)
        b = kv(ls[0]); lay = []
        for l in ls[1:]:
            o = kv(l); o.update(model=key, op=int(l.split()[1]), **{'in': o['in'], 'out': o['out']}); lay.append(o)
        append(os.path.join(RAW, f'{KN}_e2e_layers.csv'), lay, LAY)
        rl = [o for o in lay if o.get(KN) == 1]; cl = [o for o in lay if o.get(KN) == 0]
        tot = {f: sum(o.get(f, 0) for o in rl) for f in ('xpack_us', 'wbuild_us', 'mul_us', 'unpack_us', 'epi_us', 'nmul')}
        base = cpu_opt.get(key)
        row = dict(model=key, kernel=KN, weights='flash', reps=b['reps'], macs=b['macs'], mean_us=b['mean_us'], min_us=b['min_us'], max_us=b['max_us'], std_us=b['std_us'],
                   ns_per_mac=1000 * b['mean_us'] / b['macs'], plan_ms=plan_ms, layers_rsa=len(rl), layers_cpu=len(cl), cpu_opt_us=base or '',
                   speedup_vs_cpu_opt=(base / b['mean_us']) if base else '', rsa_xpack_us=tot['xpack_us'], rsa_wbuild_us=tot['wbuild_us'], rsa_mul_us=tot['mul_us'],
                   rsa_unpack_us=tot['unpack_us'], rsa_epi_us=tot['epi_us'], rsa_nmul=tot['nmul'], cpu_side_us=sum(o['us'] for o in lay if o.get(KN) != 1))
        append(os.path.join(RAW, f'{KN}_e2e_latency.csv'), [row], LAT); est_us[key] = b['mean_us']
        print('%-8s %s  %d reps  mean %12.1f us  (cpu opt %s us -> %s)  layers packed %d, on CPU %d   mul %.0f wbuild %.0f pack %.0f unpack %.0f us  nmul %d  [%.0fs]' % (
            key, KN, b['reps'], b['mean_us'], '%.1f' % base if base else '?', '%.3fx' % (base / b['mean_us']) if base else '?', len(rl), len(cl),
            tot['mul_us'], tot['wbuild_us'], tot['xpack_us'], tot['unpack_us'], tot['nmul'], time.time() - t0), flush=True)

if not args.skip_accuracy:
    ids = feats['hello']['id']; y = feats['hello']['y']                       # same 240 clips as run_cpu.py, same order
    for key in names:
        sim = np.load(os.path.join(ART, key + '_sim.npz'))
        est = est_us.get(key, models[key]['macs'] * 2.0) / 1e6
        n = int(max(3, min(args.n_clips, len(ids), args.clip_budget_s / max(est, 1e-3))))
        bd.send(f'RUN {idx[key]} {KID} {n}'); until_ready(bd); rows = []; t0 = time.time()
        for i in range(n):
            bd.frame(quant_input(key, i))
            while True:
                ln = bd.readline(timeout=max(600, 5 * est))
                if ln.startswith('R %d BAD' % i): bd.frame(quant_input(key, i)); continue
                if ln.startswith('R '): break
            t = ln.split(); pred, us = int(t[2]), float(t[3]); acc = np.array([int(v) for v in t[4:]], np.int32)
            ref = sim['acc'][ids[i]]
            rows.append(dict(model=key, kernel=KN, clip=int(ids[i]), label=int(y[i]), board_pred=pred, sim_pred=int(sim['pred'][ids[i]]),
                             bit_exact=int(np.array_equal(acc, ref)), us=us))
        bd.lines_until('END', 30)
        append(os.path.join(RAW, f'{KN}_e2e_clips_{key}.csv'), rows, list(rows[0]))
        be = np.mean([r['bit_exact'] for r in rows]); ac = np.mean([r['board_pred'] == r['label'] for r in rows]); us = np.array([r['us'] for r in rows])
        print(('%-8s ' + KN + '  %3d clips  bit-exact %.1f%%  board acc %.1f%%  latency mean %.1f us (min %.1f max %.1f)  [%.0fs]') % (
            key, n, 100 * be, 100 * ac, us.mean(), us.min(), us.max(), time.time() - t0), flush=True)
