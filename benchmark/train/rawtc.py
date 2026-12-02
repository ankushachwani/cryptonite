"""Models with a long 1-D filter bank in front. Any model of the zoo keeps its body and its MFCC front end is replaced by learned long filters on the raw 4-bit audio:
   audio (4-bit, 0..15) -> C filters x 128 taps (4-bit signed weights) -> ReLU -> average pool -> BatchNorm -> the model's own body
The filter bank is shaped so the body sees the same feature map as with MFCC: 'tang' bodies 99 x 40 (40 filters, pool 160), 'hello' bodies 49 x 10 (10 filters, pool 320)."""
import os, sys
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common.zoo import ZOO

QSCALE = 7.5          # the filter sees q / 7.5 (0..2); export folds this into the weights
FRONT = {'tang': dict(C=40, pool=160, T=99), 'hello': dict(C=10, pool=320, T=49)}


def fake_q4(w):
    """per-output-channel symmetric 4-bit weights (|q| <= 7), straight-through gradient"""
    s = w.detach().abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.clamp(torch.round(w / s), -7, 7) * s
    return w + (q - w).detach(), s


class RawNet(nn.Module):
    def __init__(s, key='tc8', K=128):
        super().__init__()
        s.key = key; fr = FRONT[ZOO[key][0]]; s.C, s.pool, s.T, s.K = fr['C'], fr['pool'], fr['T'], K
        s.fir = nn.Conv1d(1, s.C, K, bias=True)
        nn.init.normal_(s.fir.weight, 0, 0.05); nn.init.zeros_(s.fir.bias)
        s.bn = nn.BatchNorm1d(s.C)
        s.body = ZOO[key][1]()

    def filt(s, x, w, b):
        """valid correlation y[n] = sum_k x[n+k] w[k] + b, as two matmuls per block of K outputs (block Toeplitz).
        Same math as F.conv1d (checked in check_filt), but conv1d with 128 taps is very slow on the Mac GPU. x: (B, 16000), w: (C, 1, K)."""
        C, K = w.shape[0], w.shape[2]; B, n = x.shape; nb = n // K - 1                  # K must divide 16000 (K = 128 -> 125 blocks)
        j = torch.arange(K, device=x.device).view(K, 1); r = torch.arange(K, device=x.device).view(1, K)
        w2 = w[:, 0, :]
        A = w2[:, (j - r).clamp(0, K - 1)] * ((j - r >= 0)).to(w.dtype)                # (C, j, r): taps for x_a[j]
        Bm = w2[:, (j - r + K).clamp(0, K - 1)] * ((j - r < 0)).to(w.dtype)            # taps for x_{a+1}[j]
        xb = x.view(B, n // K, K)
        y = xb[:, :nb] @ A.permute(1, 0, 2).reshape(K, C * K) + xb[:, 1:nb + 1] @ Bm.permute(1, 0, 2).reshape(K, C * K)   # (B, nb, C*K)
        y = y.view(B, nb, C, K).permute(0, 2, 1, 3).reshape(B, C, nb * K)
        return y + b.view(1, C, 1)

    def forward(s, q):                                   # q: (B, 16000) float, values 0..15
        w, _ = fake_q4(s.fir.weight)
        y = s.filt(q / QSCALE, w, s.fir.bias)[:, :, :s.T * s.pool]
        y = s.bn(F.avg_pool1d(F.relu(y), s.pool))        # (B, C, T)
        return s.body(y.transpose(1, 2).unsqueeze(1))    # (B, 1, T, C): the same shape the MFCC features have


@torch.no_grad()
def equalize_filters(model, Xq, cap=64.0, n=100):
    """Per-filter gain equalization, done once before export. All filters share one 8-bit scale at their pooled output, and the firmware
    requantizes every sample to that grid BEFORE the average pool and rounds the average. A filter whose output is much smaller than
    the loudest one lands on a few integer levels, and the BatchNorm after it magnifies that error.
    ReLU and the average pool commute with a positive scale, so filter c (weights and bias) can be multiplied by a_c > 0 and its BatchNorm
    statistics adjusted to match (eps included): the float model is unchanged. The 4-bit filter weights do not change (their per-filter
    scale absorbs a_c), nor does any layer shape.
    a_c is picked per filter from 1..cap to minimize that filter's error after requant -> pool -> rounding, relative to its own spread
    (what the BatchNorm sees), with the shared scale set by the loudest filter. Too large a gain clips the pre-pool peaks, too small
    loses resolution. Xq: 4-bit clips (calibration clips, never the eval set). Returns the gains."""
    import numpy as np
    w, _ = fake_q4(model.fir.weight); x = torch.as_tensor(Xq[:n], dtype=torch.float32)
    y = F.relu(model.filt(x / QSCALE, w, model.fir.bias)[:, :, :model.T * model.pool]).double()        # (n, C, T*pool)
    pooled = F.avg_pool1d(y, model.pool)
    S = float(pooled.max()) / 255.0                                                                       # shared scale: loudest filter fills the grid
    grid = np.unique(np.concatenate([[1.0], np.geomspace(1.0, cap, 25)]))
    a = torch.ones(model.C, dtype=torch.float32)
    for c in range(model.C):
        yc, pc = y[:, c], pooled[:, c]; sd = float(pc.std())
        if sd == 0: continue                                                                              # dead filter: leave it
        best = None
        for g in grid:
            q = torch.clamp(torch.round(yc * g / S), 0, 255)
            pq = torch.round(F.avg_pool1d(q.unsqueeze(1), model.pool).squeeze(1)) * S / g
            e = float(((pq - pc) ** 2).mean()) / sd ** 2
            if best is None or e < best[0] - 1e-12: best = (e, g)
        a[c] = best[1]
    eps = model.bn.eps
    # store the weights exactly on their 4-bit grid before scaling: otherwise float32 rounding of w * a can move a weight across a
    # rounding boundary, and the 4-bit integers the export writes would no longer be the ones the model was trained with
    model.fir.weight.copy_(w.detach() * a.view(-1, 1, 1)); model.fir.bias.mul_(a); model.bn.running_mean.mul_(a)
    model.bn.running_var.copy_(a ** 2 * (model.bn.running_var + eps) - eps)                               # (a x - a m) / sqrt(a^2 (v + eps)) = unchanged
    return a


def RawTC(): return RawNet('tc8')                        # TC-ResNet8 body (the first one built)


def check_filt():
    m = RawNet('tc8'); x = torch.randint(0, 16, (3, 16000)).float() / QSCALE; w = m.fir.weight.detach()
    a = m.filt(x, w, m.fir.bias.detach())[:, :, :15840]; b = F.conv1d(x.unsqueeze(1), w, m.fir.bias.detach())[:, :, :15840]
    return float((a - b).abs().max())
