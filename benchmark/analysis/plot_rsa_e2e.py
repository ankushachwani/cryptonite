"""End-to-end RSA inference vs the optimised CPU baseline and HiKonv packing (board numbers from results/raw/{rsa,hik}_e2e_latency.csv).
    PYTHONPATH=.cache/pylib python3 benchmark/analysis/plot_rsa_e2e.py      -> results/figures/rsa_e2e.png / .pdf
"""
import os
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NAMES = {'dnn_l': 'DNN-L', 'tc8': 'TC-ResNet8', 'tc14_15': 'TC-ResNet14-1.5', 's': 'DS-CNN-S', 'm': 'DS-CNN-M', 'l': 'DS-CNN-L',
         'res8n': 'res8-narrow', 'res8': 'res8', 'res26n': 'res26-narrow', 'res15p': 'res15p'}
SURF, INK, INK2, GRID = '#fcfcfb', '#1f1f1e', '#5f5e5a', '#e4e3df'
CPU_C, HIK_C, RSA_C = '#2a78d6', '#1baf7a', '#eb6834'
PARTS = [('rsa_mul_us', 'MPI multiply', '#6250d6'), ('rsa_unpack_us', 'bias + unpack', '#e34948'), ('rsa_wbuild_us', 'weight operand build', '#eda100'),
         ('packepi', 'activation pack + requant', '#e87ba4'), ('cpu_side_us', 'layers left on CPU', '#008300')]

d = pd.read_csv(os.path.join(ROOT, 'results', 'raw', 'rsa_e2e_latency.csv')).drop_duplicates('model', keep='last')
d = d.set_index('model').loc[[k for k in NAMES if k in set(d['model'])]].iloc[::-1]       # top-to-bottom in zoo order
d['packepi'] = d['rsa_xpack_us'] + d['rsa_epi_us']
labels = [NAMES[k] for k in d.index]; y = range(len(d))
HP = os.path.join(ROOT, 'results', 'raw', 'hik_e2e_latency.csv')
hik = pd.read_csv(HP).drop_duplicates('model', keep='last').set_index('model')['mean_us'].reindex(d.index) if os.path.exists(HP) else None

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK, 'text.color': INK})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.3), gridspec_kw={'width_ratios': [1.15, 1]}, facecolor=SURF)
for a in (a1, a2):
    a.set_facecolor(SURF); a.spines[['top', 'right', 'left']].set_visible(False); a.tick_params(axis='y', length=0)

# (a) latency, log scale
series = [('cpu', d['cpu_opt_us'], CPU_C, 'optimised CPU (baseline)')]
if hik is not None: series.append(('hik', hik, HIK_C, 'HiKonv packing on CPU multiplier'))
series.append(('rsa', d['mean_us'], RSA_C, 'RSA accelerator, unoptimised'))
h = 0.8 / len(series) - 0.02; off = {}
for si, (k, v, colr, name) in enumerate(series):
    off[k] = (len(series) - 1) / 2 * (h + 0.02) - si * (h + 0.02)          # first series on top within each model group
    a1.barh([i + off[k] for i in y], v / 1e3, h, color=colr, label=name)
a1.set_xscale('log'); a1.set_xlim(30, 4e5)
a1.set_yticks(list(y)); a1.set_yticklabels(labels)
a1.xaxis.grid(True, which='major', color=GRID, lw=0.8); a1.set_axisbelow(True)
a1.set_xticks([1e2, 1e3, 1e4, 1e5]); a1.set_xticklabels(['0.1 s', '1 s', '10 s', '100 s'])
a1.set_xlabel('latency per inference (log scale)')
def fmt_t(us): return '%.1f s' % (us / 1e6) if us >= 1e6 else '%.0f ms' % (us / 1e3)
for k, v, _, _ in series[1:]:
    for i, (r, c) in enumerate(zip(v, d['cpu_opt_us'])):
        if pd.isna(r): continue
        rel = 'same as CPU' if r / c < 1.05 else ('%.1fx slower' % (r / c) if r / c < 9.95 else '%.0fx slower' % (r / c))
        a1.text(r / 1e3 * 1.12, i + off[k], '%s  (%s)' % (fmt_t(r), rel),
                               va='center', fontsize=6.5 if len(series) > 2 else 8, color=INK2)
a1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False, fontsize=8)
a1.set_title('(a) Whole-model latency on the ESP32', loc='left', fontsize=10, fontweight='bold')

# (b) where the RSA time goes
left = [0.0] * len(d)
for col, name, colr in PARTS:
    frac = (d[col] / d['mean_us']).tolist()
    a2.barh(list(y), frac, 0.7, left=left, color=colr, label=name, edgecolor=SURF, linewidth=1.5)
    for i, (l0, f) in enumerate(zip(left, frac)):
        if f >= 0.09: a2.text(l0 + f / 2, i, '%.0f%%' % (100 * f), ha='center', va='center', fontsize=7.5, color=INK)
    left = [l0 + f for l0, f in zip(left, frac)]
a2.set_xlim(0, 1); a2.set_yticks(list(y)); a2.set_yticklabels([])
a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); a2.set_xlabel('share of RSA-path inference time')
a2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=8)
a2.set_title('(b) Where the RSA time goes', loc='left', fontsize=10, fontweight='bold')

NOTE = ['int8 models, weights in flash, 1 warm-up + 3-5 timed runs each; every output bit-exact vs the CPU kernels.',
        'HiKonv (Liu et al.): conv layers packed 2 values x 2 taps in 17-bit slots of a signed 32x32->64-bit multiply; FC layers stay on the CPU.',
        'RSA: packable conv/fc layers as Kronecker-packed big-integer multiplies via the public mbedtls API, weight operands rebuilt every multiply, no CPU overlap;'
        ' first conv of DS-CNN/res models and add/affine/GAP+FC stay on the CPU.']
fig.text(0.01, 0.005, '\n'.join(NOTE), fontsize=6.5, color=INK2)
fig.tight_layout(rect=(0, 0.07, 1, 1))
out = os.path.join(ROOT, 'results', 'figures', 'rsa_e2e')
fig.savefig(out + '.png', dpi=200, facecolor=SURF); fig.savefig(out + '.pdf', facecolor=SURF)
print('wrote', out + '.png')
