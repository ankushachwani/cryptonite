"""Long dense 1-D filters on the board (run on the host the ESP32 is plugged into, from the repo root): CPU plain / CPU packed-lane / accelerator, bit-exact against the plain kernel.
    python3 benchmark/host/run_fir.py
Writes results/raw/fir.csv, one row per configuration.
"""
import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
from board import Board, kv
CONFIGS = [(4, 4, 32, 4096), (4, 4, 64, 4096), (4, 4, 96, 4096), (4, 4, 128, 4096), (8, 8, 32, 4096), (8, 8, 64, 4096), (8, 8, 84, 4096)]
bd = Board(); rows = []
for a, w, K, L in CONFIGS:
    bd.send(f'RSA_FIR {a} {w} {K} {L}')
    for l in bd.lines_until('END', 600):
        if l.startswith('FIR '): rows.append(kv(l))
    r = rows[-1]; ns = lambda us: us * 1e3 / r['macs'] if us else float('nan')
    cpu1 = r['swar1_us'] if r['swar_ok'] else r['plain1_us']; cpu2 = r['swar2_us'] if r['swar_ok'] else r['plain2_us']
    print('a=%d w=%d K=%3d L=%d | CPU plain %5.1f / %5.1f ns/MAC (1 / 2 cores) | packed %5.1f / %5.1f | accelerator %5.1f (exact %d) | vs best CPU: 1 core %.2fx, 2 cores %.2fx' % (
        a, w, K, L, ns(r['plain1_us']), ns(r['plain2_us']), ns(r['swar1_us']), ns(r['swar2_us']), ns(r['acc_us']), r['acc_exact'],
        cpu1 / r['acc_us'] if r['acc_us'] else 0, cpu2 / r['acc_us'] if r['acc_us'] else 0), flush=True)
keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
with open(os.path.join(ROOT, 'results', 'raw', 'fir.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=keys, restval=''); wr.writeheader(); wr.writerows(rows)
