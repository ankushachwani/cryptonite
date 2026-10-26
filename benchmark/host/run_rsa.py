"""RSA/MPI accelerator study on the board. Run ON THE PI from the repo root:
    python3 benchmark/host/run_rsa.py [--models s,tc8] [--configs 8x8,4x4,2x2]
Writes results/raw/rsa_mul_grid.csv, rsa_pack_costs.csv, rsa_overlap.txt, rsa_layers.csv
"""
import argparse, csv, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from board import Board, kv
ORDER = ['dnn_l', 'tc8', 'tc14_15', 's', 'm', 'l', 'res8n', 'res8', 'res26n', 'res15p']
p = argparse.ArgumentParser(); p.add_argument('--models', default='all'); p.add_argument('--configs', default='8x8,4x4,2x2')
p.add_argument('--skip-char', action='store_true'); p.add_argument('--api-too', action='store_true', help='also run 8x8 with the public mbedtls read/write_binary path')
args = p.parse_args()
names = ORDER if args.models == 'all' else args.models.split(',')
RAW = os.path.join(ROOT, 'results', 'raw'); os.makedirs(RAW, exist_ok=True)
bd = Board(); info = bd.info(); idx = {kv(l)['key']: int(l.split()[1]) for l in info if l.startswith('MODEL')}

def write(path, rows):
    """Append rows, rewriting the file with the union of all columns (rows from different outcomes carry different fields)."""
    if not rows: return
    old = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    allrows = old + rows; keys = []
    for r in allrows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=''); w.writeheader(); w.writerows(allrows)

if not args.skip_char:
    bd.send('RSA_CHAR'); ls = bd.lines_until('END', 300); grid, pk = [], []
    for l in ls:
        t = l.split()
        if l.startswith('M '): grid.append(dict(bits_a=int(t[1]), bits_b=int(t[2]), hw_us=float(t[3]), sw_us=float(t[4]), speedup=float(t[5]), match=int(t[6])))
        elif l.startswith('J '): open(os.path.join(RAW, 'rsa_jitter.txt'), 'w').write(l + '\n')
        elif l.startswith('P '): pk.append(kv(l) if 'slot_bytes' in l else {k: v for k, v in kv(l).items()})
    write(os.path.join(RAW, 'rsa_mul_grid.csv'), grid)
    # bias_add line has a different shape: store as its own row
    write(os.path.join(RAW, 'rsa_pack_costs.csv'), pk)
    print('RSA_CHAR done:', len(grid), 'multiply sizes'); sys.stdout.flush()
    bd.send('RSA_OVERLAP'); ls = bd.lines_until('END', 300); open(os.path.join(RAW, 'rsa_overlap.txt'), 'w').write('\n'.join(ls) + '\n'); print(ls[0][:200])

runs = []
for cfg in args.configs.split(','):
    ab, wb = [int(v) for v in cfg.split('x')]; runs.append((ab, wb, 1))
if args.api_too: runs.append((8, 8, 0))
for key in names:
    for ab, wb, fast in runs:
        t0 = time.time(); bd.send(f'RSA_LAYERS {idx[key]} {ab} {wb} -1 {fast}'); ls = bd.lines_until('END', 3600); rows = []
        for l in ls:
            if not l.startswith('L '): continue
            t = l.split(); r = kv(l); r.update(model=key, op=int(t[2]))
            if 'ERR' in l: r['status'] = 'error'; r['reason'] = l.split('ERR')[1].strip()
            elif 'packed' in r and r['packed'] == 'NOFIT': r['status'] = 'nofit'
            elif 'skip' in r: r['status'] = 'skipped'
            else: r['status'] = 'ok'
            r['ab'], r['wb'], r['fastio'] = ab, wb, fast; rows.append(r)
        write(os.path.join(RAW, 'rsa_layers.csv'), rows)
        ok = [r for r in rows if r['status'] == 'ok']
        print('%-8s %dx%d fast=%d  %d layers (%d ok, %d exact)  [%.0fs]' % (key, ab, wb, fast, len(rows), len(ok), sum(r['exact'] for r in ok), time.time() - t0), flush=True)
