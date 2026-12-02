"""Trains the long-filter model (rawtc.py) on Speech Commands v0.02 and evaluates it on the official test set, same 12 classes and same
calib/eval split (inputs/manifest.csv) as the other models.

  python3 benchmark/train/train_rawtc.py --data <dir with train/ and test/ extracted> [--epochs 30]

Training data: the 10 keywords + 'unknown' (the other 25 words) from the train split (clips not in validation_list/testing_list) + generated silence.
Augmentation: random time shift (+-100 ms) and background noise. Each clip is then peak-normalized and quantized to 4 bits (common/rawfront.py is
the same step the host applies to test clips). Writes benchmark/train/rawtc.pt (best validation epoch).

Fine-tuning with distillation (same data, augmentation and validation-only model selection):
  --init raw_s.pt --teachers res15p:raw_res15p.pt,tc14_15:raw_tc14_15.pt,res26n:raw_res26n.pt --epochs 40 --lr 3e-4
"""
import argparse, csv, glob, os, sys, time, wave
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmark')); sys.path.insert(0, HERE)
from common.zoo import KW, CLASSES, FOLDER_TO_CLASS
from common.rawfront import L
from rawtc import RawNet

p = argparse.ArgumentParser()
p.add_argument('--data', required=True); p.add_argument('--key', default='tc8'); p.add_argument('--epochs', type=int, default=30); p.add_argument('--bs', type=int, default=128)
p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--n_unknown', type=int, default=4000); p.add_argument('--n_silence', type=int, default=3000)
p.add_argument('--pool_unknown', type=int, default=15000); p.add_argument('--minutes', type=float, default=0, help='stop after this many minutes (0 = no limit)')
p.add_argument('--out', default=os.path.join(HERE, 'rawtc.pt')); p.add_argument('--cache', default='')
p.add_argument('--init', default='', help='fine-tune: start from this checkpoint instead of random weights')
p.add_argument('--teachers', default='', help='distillation: comma-separated checkpoints of trained long-filter models, key:path (e.g. res15p:raw_res15p.pt); '
               'their averaged softened outputs on the same augmented batch are the soft targets')
p.add_argument('--kd_alpha', type=float, default=0.5, help='weight of the hard-label loss; 1 - alpha goes to the distillation loss')
p.add_argument('--kd_T', type=float, default=4.0, help='distillation temperature')
args = p.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
print('device', dev, flush=True)
torch.manual_seed(0); np.random.seed(0)


def read(path):
    w = wave.open(path); a = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2'); w.close()
    return np.pad(a, (0, max(0, L - len(a))))[:L]


def load_train(root):
    val = set(open(os.path.join(root, 'validation_list.txt')).read().split()); tst = set(open(os.path.join(root, 'testing_list.txt')).read().split())
    words = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and not d.startswith('_'))
    rng = np.random.RandomState(1); tr, va, unk_tr, unk_va = [], [], [], []
    for wd in words:
        for f in sorted(os.listdir(os.path.join(root, wd))):
            rel = wd + '/' + f
            if rel in tst: continue
            (va if rel in val else tr).append((rel, FOLDER_TO_CLASS.get(wd, 1)))
    kw_tr = [r for r in tr if r[1] != 1]; un_tr = [r for r in tr if r[1] == 1]; kw_va = [r for r in va if r[1] != 1]; un_va = [r for r in va if r[1] == 1]
    rng.shuffle(un_tr); rng.shuffle(un_va)
    ld = lambda rows: (np.stack([read(os.path.join(root, r)) for r, _ in rows]), np.array([c for _, c in rows], np.int64))
    Xk, yk = ld(kw_tr); Xu, yu = ld(un_tr[:args.pool_unknown]); Xvk, yvk = ld(kw_va); Xvu, yvu = ld(un_va[:len(kw_va) // 10 + 200])
    noise = [read_long(f) for f in sorted(glob.glob(os.path.join(root, '_background_noise_', '*.wav')))]
    return Xk, yk, Xu, yu, np.concatenate([Xvk, Xvu]), np.concatenate([yvk, yvu]), noise


def read_long(path):
    w = wave.open(path); a = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2'); w.close(); return a


def load_test(root, split_role=None):
    rows = list(csv.DictReader(open(os.path.join(ROOT, 'inputs', 'manifest.csv'))))
    X = np.stack([read(os.path.join(root, r['file'])) for r in rows]); y = np.array([int(r['label']) for r in rows]); role = np.array([r['role'] for r in rows])
    return X, y, role


cache = args.cache or os.path.join(args.data, 'cache.npz')
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True); Xk, yk, Xu, yu, Xv, yv = (z[k] for k in ('Xk', 'yk', 'Xu', 'yu', 'Xv', 'yv')); noise = list(z['noise'])
else:
    t0 = time.time(); Xk, yk, Xu, yu, Xv, yv, noise = load_train(os.path.join(args.data, 'train')); print('loaded train data in %.0fs' % (time.time() - t0), flush=True)
    np.savez(cache, Xk=Xk, yk=yk, Xu=Xu, yu=yu, Xv=Xv, yv=yv, noise=np.array(noise, dtype=object))
print('keyword clips %d, unknown pool %d, validation %d, noise files %d' % (len(Xk), len(Xu), len(Xv), len(noise)), flush=True)
nz = [torch.from_numpy(n.astype(np.float32) / 32768.0).to(dev) for n in noise]


nzcat = torch.cat(nz)
def noise_batch(n, g):
    st = torch.randint(0, len(nzcat) - L, (n,), generator=g).to(dev)
    return nzcat[st.unsqueeze(1) + torch.arange(L, device=dev).unsqueeze(0)]


def quant(x):                                          # same math as common/rawfront.to_q4, on a torch batch
    pk = x.abs().amax(1, keepdim=True).clamp_min(0.02)
    return torch.clamp(torch.floor((x / pk + 1.0) * 7.5 + 0.5), 0, 15)


def to_q_np(X, bs=512):
    out = []
    for i in range(0, len(X), bs): out.append(quant(torch.from_numpy(X[i:i + bs].astype(np.float32) / 32768.0).to(dev)).cpu())
    return torch.cat(out)


@torch.no_grad()
def evaluate(model, X, y, bs=256):
    model.eval(); q = to_q_np(X); pr = []
    for i in range(0, len(q), bs): pr.append(model(q[i:i + bs].to(dev)).argmax(1).cpu())
    return float((torch.cat(pr).numpy() == y).mean())


model = RawNet(args.key).to(dev)
if args.init:
    model.load_state_dict(torch.load(args.init, map_location='cpu')['model']); print('initialized from', args.init, flush=True)
teachers = []
for spec in filter(None, args.teachers.split(',')):
    tk, tp = spec.split(':', 1); t = RawNet(tk); t.load_state_dict(torch.load(tp, map_location='cpu')['model']); t.to(dev).eval()
    for q in t.parameters(): q.requires_grad_(False)
    teachers.append(t); print('teacher', tk, tp, flush=True)
opt =torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
steps_per_epoch = (len(Xk) + args.n_unknown + args.n_silence) // args.bs
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.15)
g = torch.Generator().manual_seed(0)
# silence for validation: fixed noise snippets at random levels
Xs_val = np.stack([(noise[i % len(noise)][o:o + L].astype(np.float64) * s).astype(np.int16)
                   for i, (o, s) in enumerate(zip(np.random.RandomState(5).randint(0, 90000, 400), np.random.RandomState(6).uniform(0, 1, 400)))])
Xv_all = np.concatenate([Xv, Xs_val]); yv_all = np.concatenate([yv, np.zeros(len(Xs_val), np.int64)])
best, t_start = 0.0, time.time()
if args.init:                                         # the starting point competes too: fine-tuning only replaces it if validation improves
    best = evaluate(model, Xv_all, yv_all); torch.save(dict(model=model.state_dict(), val=best, epoch=0), args.out)
    print('epoch  0  (initial)  val %.2f%%' % (100 * best), flush=True)
for ep in range(args.epochs):
    model.train(); t0 = time.time()
    iu = np.random.choice(len(Xu), args.n_unknown, replace=False)
    X = np.concatenate([Xk, Xu[iu], np.zeros((args.n_silence, L), np.int16)]); y = np.concatenate([yk, yu[iu], np.zeros(args.n_silence, np.int64)])
    perm = np.random.permutation(len(X)); tot, cnt = 0.0, 0
    for b in range(steps_per_epoch):
        idx = perm[b * args.bs:(b + 1) * args.bs]; xb = torch.from_numpy(X[idx].astype(np.float32) / 32768.0).to(dev); yb = torch.from_numpy(y[idx]).to(dev)
        n = len(idx)
        sh = torch.randint(-1600, 1601, (n,), generator=g).to(dev)                                    # time shift
        pad = F.pad(xb, (1600, 1600)); ind = torch.arange(L, device=dev).unsqueeze(0) + 1600 - sh.unsqueeze(1); xb = torch.gather(pad, 1, ind)
        nb = noise_batch(n, g); vol = torch.rand(n, device=dev) * 0.1 * (torch.rand(n, device=dev) < 0.8)
        sil = yb == 0; vol = torch.where(sil, torch.rand(n, device=dev) ** 2, vol)                       # silence = noise at random levels
        xb = xb + nb * vol.unsqueeze(1)
        qb = quant(xb); out = model(qb); loss = F.cross_entropy(out, yb)
        if teachers:
            with torch.no_grad(): pt = torch.stack([F.softmax(t(qb) / args.kd_T, 1) for t in teachers]).mean(0)
            kd = F.kl_div(F.log_softmax(out / args.kd_T, 1), pt, reduction='batchmean') * args.kd_T ** 2
            loss = args.kd_alpha * loss + (1 - args.kd_alpha) * kd
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * n; cnt += n
    acc = evaluate(model, Xv_all, yv_all)
    print('epoch %2d  loss %.3f  val %.2f%%  %.0fs' % (ep + 1, tot / cnt, 100 * acc, time.time() - t0), flush=True)
    if acc > best: best = acc; torch.save(dict(model=model.state_dict(), val=acc, epoch=ep + 1), args.out)
    if args.minutes and (time.time() - t_start) / 60 > args.minutes: print('time limit reached'); break
ck = torch.load(args.out, map_location='cpu'); model.load_state_dict(ck['model']); model.to(dev)


@torch.no_grad()
def recalibrate(model, nb=200):
    """re-estimate every BatchNorm's running mean/var on clean (no added noise) training audio, with the time shift only: the test clips are clean"""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d): m.reset_running_stats(); m.momentum = None
    model.train(); X = np.concatenate([Xk, Xu[:args.n_unknown]]); rng = np.random.RandomState(3)
    for _ in range(nb):
        idx = rng.randint(0, len(X), args.bs); xb = torch.from_numpy(X[idx].astype(np.float32) / 32768.0).to(dev)
        sh = torch.randint(-1600, 1601, (len(idx),), generator=g).to(dev); pad = F.pad(xb, (1600, 1600))
        model(quant(torch.gather(pad, 1, torch.arange(L, device=dev).unsqueeze(0) + 1600 - sh.unsqueeze(1))))
    model.eval()


a0 = evaluate(model, Xv_all, yv_all); recalibrate(model); a1 = evaluate(model, Xv_all, yv_all)
print('val before BN recalibration %.2f%%, after %.2f%%' % (100 * a0, 100 * a1), flush=True)
if a1 > a0: torch.save(dict(model=model.state_dict(), val=a1, epoch=ck['epoch']), args.out); ck = torch.load(args.out, map_location='cpu')
else: model.load_state_dict(torch.load(args.out, map_location='cpu')['model'])
Xt, yt, role = load_test(os.path.join(args.data, 'test'))
print(args.key, 'best val %.2f%% (epoch %d)   test: eval clips %.2f%%  (all 4890: %.2f%%)' % (100 * ck['val'], ck['epoch'], 100 * evaluate(model, Xt[role == 'eval'], yt[role == 'eval']), 100 * evaluate(model, Xt, yt)))
