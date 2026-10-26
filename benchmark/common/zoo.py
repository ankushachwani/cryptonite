"""Model zoo definitions (copied verbatim from kws/train_kws.py so this package can import them without
running the training script) plus front-end constants and the label set."""
import math
import torch, torch.nn as nn, torch.nn.functional as F


class DNN(nn.Module):
    def __init__(s, n_in=490, h=436, n_layers=3, n_cls=12):
        super().__init__()
        L_ = []
        for i in range(n_layers): L_ += [nn.Linear(n_in if i == 0 else h, h, bias=False), nn.BatchNorm1d(h), nn.ReLU()]
        s.net = nn.Sequential(nn.Flatten(), *L_, nn.Dropout(0.2), nn.Linear(h, n_cls))
    def forward(s, x): return s.net(x)


class TCBlock(nn.Module):
    def __init__(s, cin, cout, stride):
        super().__init__()
        s.c1 = nn.Conv1d(cin, cout, 9, stride, 4, bias=False); s.b1 = nn.BatchNorm1d(cout)
        s.c2 = nn.Conv1d(cout, cout, 9, 1, 4, bias=False); s.b2 = nn.BatchNorm1d(cout)
        s.sc = None if stride == 1 and cin == cout else \
            nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout), nn.ReLU())
    def forward(s, x):
        y = s.b2(s.c2(F.relu(s.b1(s.c1(x)))))
        return F.relu(y + (x if s.sc is None else s.sc(x)))


class TCResNet(nn.Module):
    residual = True
    def __init__(s, chans, strides, k=1.0, n_in=40, n_cls=12):
        super().__init__()
        ch = [int(c * k) for c in chans]
        s.conv = nn.Conv1d(n_in, ch[0], 3, padding=1, bias=False)
        s.blocks = nn.Sequential(*[TCBlock(a, b, st) for a, b, st in zip(ch[:-1], ch[1:], strides)])
        s.fc = nn.Linear(ch[-1], n_cls)
    def forward(s, x):
        x = s.blocks(s.conv(x.squeeze(1).transpose(1, 2)))
        return s.fc(x.mean(2))


class DSBlock(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.dw = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False); s.b1 = nn.BatchNorm2d(c)
        s.pw = nn.Conv2d(c, c, 1, bias=False); s.b2 = nn.BatchNorm2d(c)
    def forward(s, x):
        return F.relu(s.b2(s.pw(F.relu(s.b1(s.dw(x))))))


class DSCNN(nn.Module):
    def __init__(s, c=64, n_blocks=4, n_cls=12):
        super().__init__()
        s.conv = nn.Conv2d(1, c, (10, 4), stride=(2, 2), padding=(5, 1), bias=False); s.bn = nn.BatchNorm2d(c)
        s.blocks = nn.Sequential(*[DSBlock(c) for _ in range(n_blocks)])
        s.drop = nn.Dropout(0.2); s.fc = nn.Linear(c, n_cls)
    def forward(s, x):
        x = s.blocks(F.relu(s.bn(s.conv(x))))
        return s.fc(s.drop(x.mean((2, 3))))


class ResKWS(nn.Module):
    residual = True
    def __init__(s, c=45, n_layers=13, pool=(4, 3), n_cls=12):
        super().__init__()
        s.n = n_layers
        s.conv0 = nn.Conv2d(1, c, 3, padding=1, bias=False); s.pool = nn.AvgPool2d(pool)
        s.conv0.fused = s.pool.fused = True
        s.convs = nn.ModuleList([nn.Conv2d(c, c, 3, padding=1, bias=False) for _ in range(n_layers)])
        s.bns = nn.ModuleList([nn.BatchNorm2d(c) for _ in range(n_layers)])
        s.fc = nn.Linear(c, n_cls)
    def forward(s, x):
        x = s.pool(F.relu(s.conv0(x))); old = x
        for i in range(1, s.n + 1):
            y = F.relu(s.convs[i - 1](x))
            if i % 2 == 0: x = y + old; old = x
            else: x = y
            x = s.bns[i - 1](x)
        return s.fc(x.mean((2, 3)))


FSHAPE = {'hello': (49, 10), 'tang': (101, 40)}
ZOO = {   # key: (front end, constructor, label, family)
    'dnn_l':   ('hello', lambda: DNN(490, 436, 3),                                  'DNN-L',           'FC'),
    'tc8':     ('tang',  lambda: TCResNet([16, 24, 32, 48], [2, 2, 2]),             'TC-ResNet8',      '1-D conv'),
    'tc14_15': ('tang',  lambda: TCResNet([16, 24, 24, 32, 32, 48, 48], [2, 1, 2, 1, 2, 1], 1.5), 'TC-ResNet14-1.5', '1-D conv'),
    's':       ('hello', lambda: DSCNN(64, 4),                                      'DS-CNN-S',        'depthwise-sep'),
    'm':       ('hello', lambda: DSCNN(172, 4),                                     'DS-CNN-M',        'depthwise-sep'),
    'l':       ('hello', lambda: DSCNN(276, 5),                                     'DS-CNN-L',        'depthwise-sep'),
    'res8n':   ('tang',  lambda: ResKWS(19, 6, (4, 3)),                             'res8-narrow',     '3x3 conv'),
    'res8':    ('tang',  lambda: ResKWS(45, 6, (4, 3)),                             'res8',            '3x3 conv'),
    'res26n':  ('tang',  lambda: ResKWS(19, 24, (2, 2)),                            'res26-narrow',    '3x3 conv'),
    'res15p':  ('tang',  lambda: ResKWS(45, 13, (4, 3)),                            'res15p',          '3x3 conv'),
}
ORDER = list(ZOO)            # canonical model order used in every table / the firmware model index
KW = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']
CLASSES = ['silence', 'unknown'] + KW
FOLDER_TO_CLASS = {'_silence_': 0, '_unknown_': 1, **{w: i + 2 for i, w in enumerate(KW)}}
