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


def RawTC(): return RawNet('tc8')                        # TC-ResNet8 body (the first one built)


def check_filt():
    m = RawNet('tc8'); x = torch.randint(0, 16, (3, 16000)).float() / QSCALE; w = m.fir.weight.detach()
    a = m.filt(x, w, m.fir.bias.detach())[:, :, :15840]; b = F.conv1d(x.unsqueeze(1), w, m.fir.bias.detach())[:, :, :15840]
    return float((a - b).abs().max())
