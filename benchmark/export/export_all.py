"""Quantise every model in the zoo to int8, verify the IR against the PyTorch model, measure int8 accuracy on the
held-out eval clips with the bit-exact numpy executor, and write firmware/models/<key>.bin + artifacts/<key>.json.

  PYTHONPATH=.cache/pylib:benchmark python benchmark/export/export_all.py [--models s,res8] [--pct 99.99]
"""
import argparse, json, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmark')); sys.path.insert(0, HERE)
from common.zoo import ZOO, ORDER, FSHAPE, CLASSES
import qmodel as Q

p = argparse.ArgumentParser(); p.add_argument('--models', default='all'); p.add_argument('--pct', type=float, default=None, help='fixed percentile clip; default = MSE-optimal clip per tensor')
args = p.parse_args()
names = ORDER if args.models == 'all' else args.models.split(',')
meta = np.load(os.path.join(ROOT, '.cache', 'meta.npz')); y = meta['y']; role = meta['role']; board = meta['board']
FE = {k: np.load(os.path.join(ROOT, '.cache', f'feats_{k}.npy')) for k in FSHAPE}
ART = os.path.join(HERE, 'artifacts'); MOD = os.path.join(ROOT, 'benchmark', 'firmware', 'models'); os.makedirs(ART, exist_ok=True); os.makedirs(MOD, exist_ok=True)
ev, ca = role == 'eval', role == 'calib'

for key in names:
    t0 = time.time(); kind, ctor, label, fam = ZOO[key]
    m = ctor(); ck = torch.load(os.path.join(ROOT, 'cryptonite_kws', 'weights', key + '.pt'), map_location='cpu'); m.load_state_dict(ck['model']); m.eval()
    X = FE[kind]; net = Q.build_float_ir(key, m, kind, FSHAPE[kind])
    with torch.no_grad(): ref = torch.cat([m(torch.from_numpy(X[i:i + 200]).unsqueeze(1).float()) for i in range(0, 600, 200)]).numpy()
    fl = Q.run_float(net, X[:600])
    err = np.abs(fl - ref).max(); assert err < 5e-3, (key, 'float IR does not match the torch model', err)
    fp32_pred = np.concatenate([Q.run_float(net, X[i:i + 300]).argmax(1) for i in range(0, len(X), 300)])
    Q.calibrate(net, X[ca], pct=args.pct)
    qops = Q.quantize(net)
    s_in = net.t[0].scale; t = net.t[0]
    xq = np.clip(np.round(X / s_in), -127, 127).astype(np.int64).reshape(len(X), t.h, t.w, t.c)
    accs, logits = [], []
    for i in range(0, len(X), 128 if key not in ('res15p', 'res26n', 'res8') else 64):
        bs = 128 if key not in ('res15p', 'res26n', 'res8') else 64
        a, l = Q.run_int(net, qops, xq[i:i + bs]); accs.append(a); logits.append(l)
    accs, logits = np.concatenate(accs), np.concatenate(logits); pred = logits.argmax(1)
    info = Q.write_blob(net, qops, os.path.join(MOD, key + '.bin'), key, s_in)
    res = dict(key=key, label=label, family=fam, frontend=kind, n_eval=int(ev.sum()), s_in=float(s_in),
               fp32_acc=float((fp32_pred[ev] == y[ev]).mean()), int8_acc=float((pred[ev] == y[ev]).mean()),
               int8_vs_fp32_agree=float((pred[ev] == fp32_pred[ev]).mean()), **info,
               ops=[dict(i=i, type=Q.OPNAME[d['type']], tag=d['tag'], macs=int(n), k=int(k)) for i, (d, (n, k)) in enumerate(zip(qops, Q._macs(net, qops)))])
    json.dump(res, open(os.path.join(ART, key + '.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(ART, key + '_sim.npz'), acc=accs, pred=pred, fp32_pred=fp32_pred)
    print('%-8s fp32 %.2f%%  int8 %.2f%%  agree %.2f%%  macs %.2fM  weights %.1fKB  arena %.1fKB  blob %.1fKB  (%.0fs)' % (
        key, 100 * res['fp32_acc'], 100 * res['int8_acc'], 100 * res['int8_vs_fp32_agree'], info['macs'] / 1e6, info['weights'] / 1e3,
        info['arena_bytes'] / 1e3, info['blob_bytes'] / 1e3, time.time() - t0), flush=True)
