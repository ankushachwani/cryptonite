"""Quantizes trained long-filter models (benchmark/train/train_rawtc.py) and writes what the board needs, as the model variant "raw".

  python3 benchmark/export/export_rawtc.py --data <dir with test/ extracted> --keys tc8,s [--ckpt-dir <dir with raw_<key>.pt>]
  python3 benchmark/export/export_rawtc.py --data <dir> --equalize --variant raw_eq     (per-filter gain equalization, same checkpoints)

Per model:
 * float IR, checked against the PyTorch model
 * activation scales from the calib clips (inputs/manifest.csv); body weights int8, filter weights 4-bit (|w| <= 7, the training grid)
 * the integer model run with the bit-exact numpy executor (the arithmetic the ESP32 does): accuracy on the 3690 eval clips
 * benchmark/export/variants/raw/<key>.bin / .json / _sim.npz   (use_variant.sh raw puts the blobs into firmware/models)
 * inputs/rawq4_board.npz: the 240 board-subset clips as 4-bit bytes, what the host sends to the board
"""
import argparse, csv, json, os, sys, time, wave
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmark')); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'benchmark', 'train'))
import qmodel as Q
from common.rawfront import to_q4, L
from common.zoo import ZOO, ORDER, DNN, TCResNet, DSCNN, ResKWS
from rawtc import RawNet, QSCALE, equalize_filters

p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--keys', default='all')
p.add_argument('--pct', type=float, default=None, help='fixed percentile clip for activation scales; default = MSE-optimal clip per tensor')
p.add_argument('--ckpt-dir', default=os.path.join(ROOT, 'benchmark', 'train'))
p.add_argument('--variant', default='raw', help='output folder under variants/')
p.add_argument('--equalize', action='store_true', help='per-filter gain equalization before quantizing (rawtc.equalize_filters), on the calib clips'); args = p.parse_args()
keys = ORDER if args.keys == 'all' else args.keys.split(',')
rows = list(csv.DictReader(open(os.path.join(ROOT, 'inputs', 'manifest.csv'))))
y = np.array([int(r['label']) for r in rows]); role = np.array([r['role'] for r in rows]); board = np.array([int(r['board_subset']) for r in rows]); ev, ca = role == 'eval', role == 'calib'
VAR = os.path.join(HERE, 'variants', args.variant); os.makedirs(VAR, exist_ok=True)


def read(path):
    w = wave.open(path); a = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2'); w.close(); return a
Xq = np.stack([to_q4(read(os.path.join(args.data, 'test', r['file']))) for r in rows])                  # N x 16000 uint8, 0..15
assert Xq.max() <= 15
np.savez_compressed(os.path.join(ROOT, 'inputs', 'rawq4_board.npz'), x=Xq[board == 1], y=y[board == 1], id=np.where(board == 1)[0])


def add_body(net, body, src):
    """the layers of the model body on top of tensor src (same as qmodel.build_float_ir, which starts from the input tensor)"""
    if isinstance(body, DNN):
        mods = list(body.net); x = src; lins = [m for m in mods if isinstance(m, torch.nn.Linear)]; bns = [m for m in mods if isinstance(m, torch.nn.BatchNorm1d)]
        for i, (Lr, B) in enumerate(zip(lins[:-1], bns)):
            g, sh = Q._bn(B); W = Lr.weight.detach().double().numpy() * g[:, None]; x = net.fc(x, W, sh, relu=True, tag='fc%d' % i)
        Lr = lins[-1]; net.gapfc(x, Lr.weight.detach().double().numpy(), Lr.bias.detach().double().numpy(), tag='logits')
    elif isinstance(body, TCResNet):
        W, b = Q._fold_conv(body.conv, None); x = net.conv(src, W, b, (1, 1), (0, 1), relu=False, tag='conv0')
        for bi, blk in enumerate(body.blocks):
            st = blk.c1.stride[0]
            if blk.sc is None: r = x
            else:
                Ws, bs = Q._fold_conv(blk.sc[0], blk.sc[1]); r = net.conv(x, Ws, bs, (1, st), (0, 0), relu=True, tag='b%d.sc' % bi)
            W1, b1 = Q._fold_conv(blk.c1, blk.b1); a = net.conv(x, W1, b1, (1, st), (0, 4), relu=True, tag='b%d.c1' % bi)
            W2, b2 = Q._fold_conv(blk.c2, blk.b2); yy = net.conv(a, W2, b2, (1, 1), (0, 4), relu=False, tag='b%d.c2' % bi)
            x = net.add(r, yy, relu=True, tag='b%d.add' % bi)
        net.gapfc(x, body.fc.weight.detach().double().numpy(), body.fc.bias.detach().double().numpy())
    elif isinstance(body, DSCNN):
        W, b = Q._fold_conv(body.conv, body.bn); x = net.conv(src, W, b, (2, 2), (5, 1), relu=True, tag='conv0')
        for bi, blk in enumerate(body.blocks):
            Wd, bd = Q._fold_conv(blk.dw, blk.b1); x = net.conv(x, Wd, bd, (1, 1), (1, 1), groups=Wd.shape[0], relu=True, tag='dw%d' % bi)
            Wp, bp = Q._fold_conv(blk.pw, blk.b2); x = net.conv(x, Wp, bp, (1, 1), (0, 0), relu=True, tag='pw%d' % bi)
        net.gapfc(x, body.fc.weight.detach().double().numpy(), body.fc.bias.detach().double().numpy())
    elif isinstance(body, ResKWS):
        W, b = Q._fold_conv(body.conv0, None); pool = body.pool.kernel_size if isinstance(body.pool.kernel_size, tuple) else (body.pool.kernel_size,) * 2
        P = net.conv(src, W, b, (1, 1), (1, 1), relu=True, pool=tuple(pool), tag='conv0+pool'); x = P; old = P
        for i in range(1, body.n + 1):
            Wc, bc = Q._fold_conv(body.convs[i - 1], None); g, sh = Q._bn(body.bns[i - 1])
            if i % 2 == 1: x = net.conv(x, Wc, bc, (1, 1), (1, 1), relu=True, post=(g, sh), tag='conv%d' % i)
            else:
                Y = net.conv(x, Wc, bc, (1, 1), (1, 1), relu=True, tag='conv%d' % i)
                S = net.add(Y, old, relu=True, tag='res%d' % i); old = S; x = net.affine(S, g, sh, tag='bn%d' % i)
        net.gapfc(x, body.fc.weight.detach().double().numpy(), body.fc.bias.detach().double().numpy())
    else: raise ValueError(type(body))


def export(key):
    t00 = time.time(); model = RawNet(key); ck = torch.load(os.path.join(args.ckpt_dir, 'raw_%s.pt' % key), map_location='cpu'); model.load_state_dict(ck['model']); model.eval()
    if args.equalize:
        gains = equalize_filters(model, Xq[ca]); print('%s: filter gains min %.2f median %.2f max %.2f' % (key, gains.min(), gains.median(), gains.max()), flush=True)
    net = Q.Net(1, L, 1); net.name = key; net.t[0].signed = False
    w = model.fir.weight.detach().double(); sc = (w.abs().amax(dim=(1, 2)).clamp_min(1e-8) / 7.0)                  # per-filter 4-bit grid, same as training
    wint = torch.clamp(torch.round(w / sc.view(-1, 1, 1)), -7, 7); assert wint.abs().max() <= 7
    Wf = (wint * sc.view(-1, 1, 1) / QSCALE).numpy().reshape(model.C, 1, model.K, 1)                              # (cout, kh, kw, cin), acts on q = 0..15
    x = net.conv(0, Wf, model.fir.bias.detach().double().numpy(), (1, 1), (0, 0), relu=True, pool=(1, model.pool), tag='fir')
    g, sh = Q._bn(model.bn); aff = net.affine(x, g, sh, tag='bn_fir')
    if isinstance(model.body, (DSCNN, ResKWS)): net.t[aff].view = (model.T, model.C, 1)                           # the body wants frames x features x 1; same bytes
    add_body(net, model.body, aff)

    with torch.no_grad(): ref = model(torch.from_numpy(Xq[:12].astype(np.float32))).numpy()
    fl = Q.run_float(net, Xq[:12].astype(np.float64)); err = np.abs(fl - ref).max(); print('%s: float IR vs torch model: max |diff| %.2e' % (key, err), flush=True)
    assert err < 5e-3, 'float IR does not match the torch model'
    t0 = time.time(); Q.calibrate(net, Xq[ca].astype(np.float64), pct=args.pct, bs=100); print('%s: calibrated (%.0fs)' % (key, time.time() - t0), flush=True)
    net.t[0].scale = 1.0                                                                                           # input is the 4-bit integer itself
    qops = Q.quantize(net)
    f = qops[0]; ti, to = net.t[0], net.t[f['out']]; swc = (sc.numpy() / QSCALE)                                   # the filter layer keeps its 4-bit grid
    f['Wq'] = wint.numpy().astype(np.int8).reshape(model.C, 1, model.K, 1); f['wmax'] = 7
    sacc = ti.scale * swc; f['Bq'] = np.round(model.fir.bias.detach().double().numpy() / sacc).astype(np.int64)
    f['M'], f['SH'] = Q._mult_shift_vec(sacc / to.scale); f['boff'] = None
    assert np.abs(f['Bq']).max() < 2 ** 31
    xq4 = Xq.astype(np.int64).reshape(len(Xq), 1, L, 1); accs, logits = [], []; t0 = time.time()
    for i in range(0, len(xq4), 8):
        a, l = Q.run_int(net, qops, xq4[i:i + 8]); accs.append(a); logits.append(l)
        if i % 1600 == 0: print('%s:   integer model %d/%d (%.0fs)' % (key, i, len(xq4), time.time() - t0), flush=True)
    accs, logits = np.concatenate(accs), np.concatenate(logits); pred = logits.argmax(1)
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'; m2 = model.to(dev)
    with torch.no_grad(): fp = np.concatenate([m2(torch.from_numpy(Xq[i:i + 200].astype(np.float32)).to(dev)).argmax(1).cpu().numpy() for i in range(0, len(Xq), 200)])
    info = Q.write_blob(net, qops, os.path.join(VAR, key + '.bin'), key, 1.0)
    base = os.path.join(HERE, 'artifacts', key + '.json'); b = json.load(open(base)) if os.path.exists(base) else {}
    res = dict(key=key, label=ZOO[key][2] + ' + long filters', variant=args.variant, n_eval=int(ev.sum()), s_in=1.0, fp32_acc=float((fp[ev] == y[ev]).mean()), int8_acc=float((pred[ev] == y[ev]).mean()),
               int8_vs_fp32_agree=float((pred[ev] == fp[ev]).mean()), all4890_acc=float((pred == y).mean()), val_acc=ck.get('val'), mfcc_int8_acc=b.get('int8_acc'), mfcc_fp32_acc=b.get('fp32_acc'),
               filters=model.C, taps=model.K, pool=model.pool, equalized=bool(args.equalize), **info,
               ops=[dict(i=i, type=Q.OPNAME[d['type']], tag=d['tag'], macs=int(n), k=int(k)) for i, (d, (n, k)) in enumerate(zip(qops, Q._macs(net, qops)))])
    json.dump(res, open(os.path.join(VAR, key + '.json'), 'w'), indent=1); np.savez_compressed(os.path.join(VAR, key + '_sim.npz'), acc=accs, pred=pred, fp32_pred=fp)
    print('%-8s fp32 %.2f%%  int %.2f%%  agree %.2f%%  (eval clips %d)  macs %.1fM  weights %.1fKB  arena %.1fKB  blob %.1fKB  [%.0fs]' % (
        key, 100 * res['fp32_acc'], 100 * res['int8_acc'], 100 * res['int8_vs_fp32_agree'], res['n_eval'], info['macs'] / 1e6, info['weights'] / 1e3, info['arena_bytes'] / 1e3,
        info['blob_bytes'] / 1e3, time.time() - t00), flush=True)


for k in keys: export(k)
