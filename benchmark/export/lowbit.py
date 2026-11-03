"""Builds the 4-bit weight versions of the int8 models straight from the model blobs, no checkpoints needed.

    PYTHONPATH=.cache/pylib:benchmark python benchmark/export/lowbit.py [--models s,tc8] [--variants w4a8]

w4a8 = 4-bit weights (|w| <= 7), activations stay int8. Smaller weights mean smaller products, so more fit in each multiply.

This is post-training only, no retraining. Each output channel's weights get re-rounded to 4 bits using the scale with the lowest error,
and the requant multipliers and biases absorb the change. Output goes to benchmark/export/variants/<variant>/ as a normal model blob, a json
and the numpy simulation that the board gets checked against. `--variants int8` copies the original models there too, so use_variant.sh
can switch back.
"""
import argparse, json, math, os, shutil, struct, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmark')); sys.path.insert(0, HERE)
from common.zoo import ZOO, ORDER, FSHAPE
import qmodel as Q

MOD = os.path.join(ROOT, 'benchmark', 'firmware', 'models'); ART = os.path.join(HERE, 'artifacts'); VAR = os.path.join(HERE, 'variants')
WMAX4 = 7


class Net:                                                  # the bits of the float IR that run_int and write_blob need
    def __init__(s, tens, ops): s.t = tens; s.ops = ops


def load_blob(path):
    b = open(path, 'rb').read()
    magic, ver, name, n_ops, n_ten, ops_off, ten_off, data_off, arena, in_n, head, s_in, ih, iw, ic, ncls, macs, params = struct.unpack_from('<4s I 16s 8I f 6I', b, 0)
    assert magic == b'KWSM'
    tens = []
    for i in range(n_ten):
        off, n, h, w, c, sg = struct.unpack_from('<IIhhhBx', b, ten_off + 16 * i); t = Q.Tn(h, w, c, bool(sg)); tens.append(t)
    def arr(dt, off, n): return np.frombuffer(b, dtype=dt, count=n, offset=data_off + off).copy()
    qops = []
    for i in range(n_ops):
        f = struct.unpack_from('<8B 4h 4h 4h 4h 4h 7I iiii I I', b, ops_off + 128 * i)
        ty, relu, in_s, out_s, in_sb, flags = f[:6]; a, bt, out, out2, cin, cout, groups, _pad, kh, kw, sh, sw, ph, pw, pool_h, pool_w, ih_, iw_, oh_, ow_ = f[8:28]
        w_off, b_off, m_off, sh_off, bo_off, fs_off, fb_off, ma, mb, ash, _p2, k, _m = f[28:41]
        d = dict(type=ty, a=a, out=out, tag='op%d' % i)
        if ty in (Q.OP_CONV, Q.OP_FC):
            if ty == Q.OP_CONV and flags & 1: d['Wq'] = arr(np.int8, w_off, kh * kw * cin).reshape(kh, kw, cin)
            elif ty == Q.OP_CONV: d['Wq'] = arr(np.int8, w_off, cout * kh * kw * (cin // groups)).reshape(cout, kh, kw, cin // groups)
            else: d['Wq'] = arr(np.int8, w_off, cout * cin).reshape(cout, cin)
            d['Bq'] = arr(np.int32, b_off, cout).astype(np.int64); d['M'] = arr(np.int32, m_off, cout).astype(np.int64); d['SH'] = arr(np.uint8, sh_off, cout).astype(np.int64)
            d['boff'] = arr(np.int16, bo_off, cout).astype(np.int64) if bo_off else None
            d['relu'] = bool(relu)
            if ty == Q.OP_CONV: d.update(groups=groups, stride=(sh, sw), pad=(ph, pw), pool=(pool_h, pool_w), kh=kh, kw=kw)
            else: d.update(groups=1, stride=(1, 1), pad=(0, 0), pool=(1, 1), kh=1, kw=1)
        elif ty == Q.OP_ADD: d.update(bt=bt, ma=ma, mb=mb, ash=ash, relu=bool(relu))
        elif ty == Q.OP_AFFINE:
            d['M'] = arr(np.int32, m_off, cout).astype(np.int64); d['SH'] = arr(np.uint8, sh_off, cout).astype(np.int64); d['boff'] = arr(np.int16, bo_off, cout).astype(np.int64)
        elif ty == Q.OP_GAPFC:
            d['Wq'] = arr(np.int8, w_off, cout * cin).reshape(cout, cin); d['fscale'] = arr(np.float32, fs_off, cout); d['fbias'] = arr(np.float32, fb_off, cout)
        qops.append(d)
    ops = [dict(a=d['a'], out=d['out'], **({'bt': d['bt']} if 'bt' in d else {})) for d in qops]
    return Net(tens, ops), qops, s_in, name.rstrip(b'\0').decode()


def chan_axis(d): return -1 if (d['type'] == Q.OP_CONV and d['groups'] > 1) else 0       # depthwise weights are (kh, kw, c)


def requant_weights(W, ax):
    """int8 weights -> (4-bit weights, per-channel scale s with W ~= s * W4). Picks the s with the lowest squared error."""
    Wf = np.moveaxis(W.astype(np.float64), ax, 0); n = Wf.shape[0]; flat = Wf.reshape(n, -1)
    W4 = np.zeros_like(flat); sc = np.ones(n)
    for c in range(n):
        mx = np.abs(flat[c]).max()
        if mx == 0: continue
        best = None
        for u in np.linspace(0.45, 1.0, 45):
            s = mx / WMAX4 * u; q = np.clip(np.round(flat[c] / s), -WMAX4, WMAX4); e = ((flat[c] - s * q) ** 2).sum()
            if best is None or e < best[0]: best = (e, s, q)
        sc[c] = best[1]; W4[c] = best[2]
    return np.moveaxis(W4.reshape(Wf.shape), 0, ax).astype(np.int8), sc


def make_variant(qops):
    out = []
    for d in qops:
        n = dict(d); ty = d['type']
        if ty in (Q.OP_CONV, Q.OP_FC, Q.OP_GAPFC):
            ax = chan_axis(d); W4, sc = requant_weights(d['Wq'], ax); n['Wq'] = W4; n['wmax'] = WMAX4; scv = sc.reshape(-1)
            if ty == Q.OP_GAPFC: n['fscale'] = (d['fscale'].astype(np.float64) * scv).astype(np.float32)
            else:
                r = d['M'].astype(np.float64) * 2.0 ** (-d['SH'].astype(np.float64)) * scv
                n['M'], n['SH'] = Q._mult_shift_vec(r); n['Bq'] = np.round(d['Bq'] / scv).astype(np.int64)
        elif ty == Q.OP_ADD:
            ra = d['ma'] / 2.0 ** d['ash']; rb = d['mb'] / 2.0 ** d['ash']
            sh = min(max(30 - int(math.ceil(math.log2(max(ra, rb, 1e-9)))), 8), 40)
            n.update(ma=int(round(ra * 2 ** sh)), mb=int(round(rb * 2 ** sh)), ash=sh)
        elif ty == Q.OP_AFFINE:
            n['M'], n['SH'] = Q._mult_shift_vec(d['M'].astype(np.float64) * 2.0 ** (-d['SH'].astype(np.float64)))
        out.append(n)
    return out


def quant_input(X, s_in, net):
    t = net.t[0]; return np.clip(np.round(X / s_in), -127, 127).astype(np.int64).reshape(len(X), t.h, t.w, t.c)


def run_all(net, qops, xq, key):
    bs = 64 if key in ('res15p', 'res26n', 'res8') else 128; acc, lg = [], []
    for i in range(0, len(xq), bs):
        a, l = Q.run_int(net, qops, xq[i:i + bs]); acc.append(a); lg.append(l)
    return np.concatenate(acc), np.concatenate(lg)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--models', default='all'); p.add_argument('--variants', default='w4a8')
    p.add_argument('--check', type=int, default=0, help='also check the blob loader reproduces the int8 simulation on this many clips')
    args = p.parse_args(); names = ORDER if args.models == 'all' else args.models.split(',')
    meta = np.load(os.path.join(ROOT, '.cache', 'meta.npz')); y, role = meta['y'], meta['role']; ev = role == 'eval'
    FE = {k: np.load(os.path.join(ROOT, '.cache', f'feats_{k}.npy')) for k in FSHAPE}
    for var in args.variants.split(','):
        os.makedirs(os.path.join(VAR, var), exist_ok=True)
        for key in names:
            t0 = time.time(); kind = ZOO[key][0]; X = FE[kind]; js = json.load(open(os.path.join(ART, key + '.json'))); sim = np.load(os.path.join(ART, key + '_sim.npz'))
            dst = os.path.join(VAR, var, key)
            if var == 'int8':
                shutil.copy(os.path.join(MOD, key + '.bin'), dst + '.bin'); shutil.copy(os.path.join(ART, key + '.json'), dst + '.json'); shutil.copy(os.path.join(ART, key + '_sim.npz'), dst + '_sim.npz')
                print('%-8s int8 copied' % key); continue
            src = os.path.join(VAR, 'int8', key + '.bin') if os.path.exists(os.path.join(VAR, 'int8', key + '.bin')) else os.path.join(MOD, key + '.bin')
            net, qops, s_in, _ = load_blob(src)
            if args.check:
                n = args.check; a, _ = run_all(net, qops, quant_input(X[:n], js['s_in'], net), key)
                assert np.array_equal(a, sim['acc'][:n]), (key, 'blob loader does not reproduce the int8 simulation')
            vq = make_variant(qops); s_new = js['s_in']
            acc, lg = run_all(net, vq, quant_input(X, s_new, net), key); pred = lg.argmax(1)
            info = Q.write_blob(net, vq, dst + '.bin', key, s_new)
            res = dict(js); res.update(variant=var, s_in=float(s_new), acc=float((pred[ev] == y[ev]).mean()), int8_acc=js['int8_acc'], agree_with_int8=float((pred[ev] == sim['pred'][ev]).mean()),
                       weights_bits=4, act_bits=8, **{k: info[k] for k in ('arena_bytes', 'blob_bytes')})
            json.dump(res, open(dst + '.json', 'w'), indent=1)
            np.savez_compressed(dst + '_sim.npz', acc=acc, pred=pred, fp32_pred=sim['fp32_pred'])
            print('%-8s %-5s acc %.2f%%  (fp32 %.2f%%  int8 %.2f%%)  agree-with-int8 %.2f%%  [%.0fs]' % (key, var, 100 * res['acc'], 100 * js['fp32_acc'], 100 * js['int8_acc'], 100 * res['agree_with_int8'], time.time() - t0), flush=True)
