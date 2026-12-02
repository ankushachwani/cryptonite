"""Quantization-aware fine-tuning of a trained long-filter model (rawtc.py / train_rawtc.py).

  python3 benchmark/train/finetune_qat.py --cache <cache.npz from train_rawtc.py> --key s --epochs 12 --out benchmark/train/qat/raw_s.pt

Starts from benchmark/train/raw_<key>.pt and trains with the integer model's rounding in the forward pass, so the weights learn to
live with it. The quantization points are the ones export_rawtc.py / qmodel.py use:
  * filter: 4-bit weights (as in training); its output is requantized to uint8 per sample BEFORE the average pool, at the pooled
    tensor's scale (that is what the firmware does), then pooled with rounding
  * every body conv/fc: int8 weights, one scale per output channel (BN folding scales a channel, so this equals quantizing the folded weights)
  * every activation tensor of the integer model: int8 (signed) or uint8 (after ReLU), one scale per tensor
Rounding uses a straight-through gradient. BatchNorm trains as it did originally (batch statistics) and is re-estimated on clean training clips after every epoch, or stays
frozen with --bn frozen. Filter gains are equalized first
(rawtc.equalize_filters, the same step as export_rawtc.py --equalize).
Activation scales are re-chosen at the start of every epoch on clean training clips, with the same MSE-optimal clip search as
qmodel.calibrate. The export still calibrates on the calib clips, so nothing here touches the test set.
The integer pool's rounding of the average is modelled too. The model graph and layer shapes do not change: the exported blob has the same ops, so board latency is unchanged.
Keeps the epoch with the best validation accuracy of the fake-quantized model (validation = the training set's validation list).
"""
import argparse, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmark')); sys.path.insert(0, HERE)
from common.zoo import DNN, TCResNet, DSCNN, ResKWS
from common.rawfront import L
from rawtc import RawNet, QSCALE, fake_q4, equalize_filters

p = argparse.ArgumentParser()
p.add_argument('--cache', required=True); p.add_argument('--key', required=True); p.add_argument('--epochs', type=int, default=12)
p.add_argument('--bs', type=int, default=128); p.add_argument('--lr', type=float, default=5e-5); p.add_argument('--n_unknown', type=int, default=4000)
p.add_argument('--n_silence', type=int, default=3000); p.add_argument('--init', default=''); p.add_argument('--out', required=True)
p.add_argument('--bn', default='train', choices=['train', 'frozen']); p.add_argument('--no-equalize', action='store_true')
p.add_argument('--minutes', type=float, default=0, help='stop after this many minutes (0 = no limit)')
args = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(0); np.random.seed(0)


# ---------------------------------------------------------------- fake quantization
class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return torch.round(x)
    @staticmethod
    def backward(ctx, g): return g


def fq_w8(w):
    """int8 weights, one symmetric scale per output channel (dim 0)"""
    s = w.detach().abs().amax(dim=tuple(range(1, w.dim())), keepdim=True).clamp_min(1e-12) / 127.0
    return torch.clamp(RoundSTE.apply(w / s), -127, 127) * s


def mse_clip(v, signed, nsamp=40000):
    """qmodel.calibrate's clip search on one tensor (a random sample of its values)"""
    v = v.detach().flatten().float()
    if v.numel() > nsamp: v = v[torch.randint(0, v.numel(), (nsamp,), device=v.device)]
    v = v.cpu().double().numpy(); qmax = 127.0 if signed else 255.0; av = np.abs(v); best = None
    for c in np.concatenate([np.percentile(av, [99, 99.5, 99.9, 99.95, 99.99, 99.999, 100]), av.max() * np.linspace(0.3, 1.0, 15)]):
        sc = max(c, 1e-8) / qmax; q = np.clip(np.round(v / sc), -127 if signed else 0, qmax) * sc; e = float(((v - q) ** 2).mean())
        if best is None or e < best[0]: best = (e, c)
    return max(float(best[1]), 1e-8) / qmax


class Act:
    """per-tensor activation quantizer registry. mode 'calib': choose each scale from the tensor as it flows (upstream already
    quantized), 'q': quantize with the stored scales, 'float': pass through"""
    def __init__(s): s.scale = {}; s.mode = 'float'
    def __call__(s, x, name, signed, ref=None):
        """ref: the tensor the scale is chosen on (default x). Used for the pre-pool requant, whose scale is the pooled tensor's."""
        if s.mode == 'float': return x
        if s.mode == 'calib': s.scale[name] = mse_clip(x if ref is None else ref, signed)
        sc = s.scale[name]; lo, hi = (-127, 127) if signed else (0, 255)
        return torch.clamp(RoundSTE.apply(x / sc), lo, hi) * sc


A = Act()


def bn_eval(bn, x):
    """BatchNorm as the model was trained: batch statistics while training (running stats updated), running stats in eval mode.
    --bn frozen uses the running stats throughout."""
    train = bn.training and not args.bn == 'frozen'; mom = 0.0
    if train:
        if bn.momentum is None: bn.num_batches_tracked += 1; mom = 1.0 / float(bn.num_batches_tracked)   # cumulative average (re-estimate)
        else: mom = bn.momentum
    return F.batch_norm(x, bn.running_mean, bn.running_var, bn.weight, bn.bias, train, mom, bn.eps)


def conv(m, x, **kw):
    f = F.conv1d if isinstance(m, nn.Conv1d) else F.conv2d
    return f(x, fq_w8(m.weight), m.bias, m.stride, m.padding, m.dilation, m.groups)


def pool_prequant(y, pool_fn, name):
    """requant every pre-pool element at the POOLED tensor's scale, then average (the integer model's conv+pool epilogue)"""
    if A.mode == 'float': return pool_fn(y)
    ref = pool_fn(y.detach()) if A.mode == 'calib' else None
    p = pool_fn(A(y, name, False, ref=ref)); sc = A.scale[name]
    return RoundSTE.apply(p / sc) * sc                     # the integer pool rounds the average back onto the uint8 grid


def qforward(model, q):
    w, _ = fake_q4(model.fir.weight)
    y = F.relu(model.filt(q / QSCALE, w, model.fir.bias)[:, :, :model.T * model.pool])
    y = pool_prequant(y, lambda t: F.avg_pool1d(t, model.pool), 'fir')
    y = A(bn_eval(model.bn, y), 'bn_fir', True)
    x = y.transpose(1, 2).unsqueeze(1)                                                  # (B, 1, T, C)
    b = model.body
    if isinstance(b, DNN):
        mods = list(b.net); lins = [m for m in mods if isinstance(m, nn.Linear)]; bns = [m for m in mods if isinstance(m, nn.BatchNorm1d)]
        x = x.flatten(1)
        for i, (Lr, B) in enumerate(zip(lins[:-1], bns)): x = A(F.relu(bn_eval(B, F.linear(x, fq_w8(Lr.weight), Lr.bias))), 'fc%d' % i, False)
        return F.linear(x, fq_w8(lins[-1].weight), lins[-1].bias)
    if isinstance(b, TCResNet):
        x = A(conv(b.conv, x.squeeze(1).transpose(1, 2)), 'conv0', True)
        for bi, blk in enumerate(b.blocks):
            r = x if blk.sc is None else A(F.relu(bn_eval(blk.sc[1], conv(blk.sc[0], x))), 'b%d.sc' % bi, False)
            a = A(F.relu(bn_eval(blk.b1, conv(blk.c1, x))), 'b%d.c1' % bi, False)
            yy = A(bn_eval(blk.b2, conv(blk.c2, a)), 'b%d.c2' % bi, True)
            x = A(F.relu(r + yy), 'b%d.add' % bi, False)
        return F.linear(x.mean(2), fq_w8(b.fc.weight), b.fc.bias)
    if isinstance(b, DSCNN):
        x = A(F.relu(bn_eval(b.bn, conv(b.conv, x))), 'conv0', False)
        for bi, blk in enumerate(b.blocks):
            x = A(F.relu(bn_eval(blk.b1, conv(blk.dw, x))), 'dw%d' % bi, False)
            x = A(F.relu(bn_eval(blk.b2, conv(blk.pw, x))), 'pw%d' % bi, False)
        return F.linear(b.drop(x.mean((2, 3))), fq_w8(b.fc.weight), b.fc.bias)
    if isinstance(b, ResKWS):
        x = pool_prequant(F.relu(conv(b.conv0, x)), b.pool, 'conv0'); old = x
        for i in range(1, b.n + 1):
            yy = F.relu(conv(b.convs[i - 1], x))
            if i % 2 == 1: x = A(bn_eval(b.bns[i - 1], yy), 'conv%d' % i, True)
            else:
                yy = A(yy, 'conv%d' % i, False); S = A(F.relu(yy + old), 'res%d' % i, False); old = S
                x = A(bn_eval(b.bns[i - 1], S), 'bn%d' % i, True)
        return F.linear(x.mean((2, 3)), fq_w8(b.fc.weight), b.fc.bias)
    raise ValueError(type(b))


# ---------------------------------------------------------------- data (same pipeline as train_rawtc.py)
z = np.load(args.cache, allow_pickle=True); Xk, yk, Xu, yu, Xv, yv = (z[k] for k in ('Xk', 'yk', 'Xu', 'yu', 'Xv', 'yv')); noise = list(z['noise'])
nzcat = torch.cat([torch.from_numpy(n.astype(np.float32) / 32768.0) for n in noise]).to(dev)
g = torch.Generator().manual_seed(0)


def noise_batch(n):
    st = torch.randint(0, len(nzcat) - L, (n,), generator=g).to(dev)
    return nzcat[st.unsqueeze(1) + torch.arange(L, device=dev).unsqueeze(0)]


def quant(x):
    pk = x.abs().amax(1, keepdim=True).clamp_min(0.02)
    return torch.clamp(torch.floor((x / pk + 1.0) * 7.5 + 0.5), 0, 15)


def shift(xb):
    sh = torch.randint(-1600, 1601, (len(xb),), generator=g).to(dev); pad = F.pad(xb, (1600, 1600))
    return torch.gather(pad, 1, torch.arange(L, device=dev).unsqueeze(0) + 1600 - sh.unsqueeze(1))


Xs_val = np.stack([(noise[i % len(noise)][o:o + L].astype(np.float64) * s).astype(np.int16)
                   for i, (o, s) in enumerate(zip(np.random.RandomState(5).randint(0, 90000, 400), np.random.RandomState(6).uniform(0, 1, 400)))])
Xv_all = np.concatenate([Xv, Xs_val]); yv_all = np.concatenate([yv, np.zeros(len(Xs_val), np.int64)])
Qv = torch.cat([quant(torch.from_numpy(Xv_all[i:i + 512].astype(np.float32) / 32768.0).to(dev)).cpu() for i in range(0, len(Xv_all), 512)])


@torch.no_grad()
def evaluate(model, mode):
    model.eval(); A.mode = mode; pr = []
    for i in range(0, len(Qv), 256): pr.append(qforward(model, Qv[i:i + 256].to(dev)).argmax(1).cpu())
    return float((torch.cat(pr).numpy() == yv_all).mean())


@torch.no_grad()
def calibrate(model, n=512):
    """activation scales from clean, time-shifted training clips (keywords + unknown), one pass with upstream already quantized"""
    model.eval(); X = np.concatenate([Xk, Xu[:args.n_unknown]]); idx = np.random.RandomState(7).randint(0, len(X), n)
    A.mode = 'calib'; qforward(model, quant(shift(torch.from_numpy(X[idx].astype(np.float32) / 32768.0).to(dev)))); A.mode = 'q'


@torch.no_grad()
def recalibrate_bn(model, nb=100):
    """re-estimate every BatchNorm's running stats on clean, time-shifted training clips, fake-quantized forward (train_rawtc.py does the
    same once at the end of training). Training-batch statistics come from noisy, augmented audio; the test clips are clean."""
    bns = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    for m in bns: m.reset_running_stats(); m.momentum = None; m.train()
    X = np.concatenate([Xk, Xu[:args.n_unknown]]); rng = np.random.RandomState(3)
    for _ in range(nb): qforward(model, quant(shift(torch.from_numpy(X[rng.randint(0, len(X), args.bs)].astype(np.float32) / 32768.0).to(dev))))
    for m in bns: m.momentum = 0.1
    model.eval()


# ---------------------------------------------------------------- fine-tune
model = RawNet(args.key); init = args.init or os.path.join(HERE, 'raw_%s.pt' % args.key)
ck = torch.load(init, map_location='cpu'); model.load_state_dict(ck['model']); model.eval()
if not args.no_equalize:                                                                 # same step as export_rawtc --equalize, on clean training clips
    Xe = np.concatenate([Xk, Xu[:args.n_unknown]])[np.random.RandomState(8).randint(0, len(Xk) + args.n_unknown, 400)]
    gains = equalize_filters(model, quant(torch.from_numpy(Xe.astype(np.float32) / 32768.0)).numpy()); print('filter gains: median %.2f max %.2f' % (gains.median(), gains.max()), flush=True)
model.to(dev)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
acc_f = evaluate(model, 'float'); calibrate(model); acc_q = evaluate(model, 'q')
print('%s start: val float %.2f%%, fake-quant %.2f%% (from %s)' % (args.key, 100 * acc_f, 100 * acc_q, init), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
steps = (len(Xk) + args.n_unknown + args.n_silence) // args.bs
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps)
best = acc_q; torch.save(dict(model={k: v.cpu() for k, v in model.state_dict().items()}, val=acc_q, epoch=0, val_float=acc_f, qat=True, init=init), args.out)
t_start = time.time()
for ep in range(args.epochs):
    calibrate(model); model.eval()
    for m in model.modules():                                                           # dropout stays off; BatchNorm per --bn
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)): m.train()
    t0 = time.time(); iu = np.random.choice(len(Xu), args.n_unknown, replace=False)
    X = np.concatenate([Xk, Xu[iu], np.zeros((args.n_silence, L), np.int16)]); y = np.concatenate([yk, yu[iu], np.zeros(args.n_silence, np.int64)])
    perm = np.random.permutation(len(X)); tot, cnt = 0.0, 0
    for bstep in range(steps):
        idx = perm[bstep * args.bs:(bstep + 1) * args.bs]; xb = torch.from_numpy(X[idx].astype(np.float32) / 32768.0).to(dev); yb = torch.from_numpy(y[idx]).to(dev)
        n = len(idx); xb = shift(xb)
        vol = torch.rand(n, device=dev) * 0.1 * (torch.rand(n, device=dev) < 0.8); vol = torch.where(yb == 0, torch.rand(n, device=dev) ** 2, vol)
        xb = xb + noise_batch(n) * vol.unsqueeze(1)
        loss = F.cross_entropy(qforward(model, quant(xb)), yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * n; cnt += n
    if args.bn == 'train': A.mode = 'q'; recalibrate_bn(model)
    calibrate(model); acc = evaluate(model, 'q')
    print('%s epoch %2d  loss %.3f  val fake-quant %.2f%%  %.0fs' % (args.key, ep + 1, tot / cnt, 100 * acc, time.time() - t0), flush=True)
    if acc > best:
        best = acc; torch.save(dict(model={k: v.cpu() for k, v in model.state_dict().items()}, val=acc, epoch=ep + 1, val_float=evaluate(model, 'float'), qat=True, init=init), args.out)
    if args.minutes and (time.time() - t_start) / 60 > args.minutes: print('time limit reached', flush=True); break
print('%s best val fake-quant %.2f%% -> %s' % (args.key, 100 * best, args.out), flush=True)
