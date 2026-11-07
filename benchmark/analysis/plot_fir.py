"""Long 1-D filters: CPU on one and two cores vs the accelerator, from results/raw/fir.csv.
    python3 benchmark/analysis/plot_fir.py
Writes results/figures/fir_speed.png|pdf and results/tables/fir.csv|md
"""
import os
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW, FIG, TAB = (os.path.join(ROOT, 'results', d) for d in ('raw', 'figures', 'tables'))
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e1e0d9'
COL = {'cpu1': '#898781', 'cpu2': '#2a78d6', 'acc': '#eb6834'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK,
                     'text.color': INK, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

d = pd.read_csv(os.path.join(RAW, 'fir.csv'))
assert (d.acc_exact == 1).all(), 'accelerator result not bit-exact'
d['cpu1_us'] = d.apply(lambda r: r.swar1_us if r.swar_ok else r.plain1_us, axis=1)      # best CPU kernel for that data width
d['cpu2_us'] = d.apply(lambda r: r.swar2_us if r.swar_ok else r.plain2_us, axis=1)
for k in ('cpu1', 'cpu2', 'acc'): d[k + '_ns'] = d[k + '_us'] * 1e3 / d.macs
d['vs_1core'] = d.cpu1_us / d.acc_us; d['vs_2core'] = d.cpu2_us / d.acc_us
d['data'] = d.a.astype(str) + '-bit'
t = d[['data', 'K', 'slot_bits', 'cpu1_ns', 'cpu2_ns', 'acc_ns', 'vs_1core', 'vs_2core']].round(2)
t.to_csv(os.path.join(TAB, 'fir.csv'), index=False)
cols = list(t.columns)
open(os.path.join(TAB, 'fir.md'), 'w').write('\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)] +
    ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in t.values]) + '\n')
print(t.to_string(index=False))

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, bits in zip(axs, ('4-bit', '8-bit')):
    s = d[d.data == bits]; x = range(len(s)); w = 0.27
    for i, (k, lab) in enumerate((('cpu1', 'best CPU, 1 core'), ('cpu2', 'best CPU, 2 cores'), ('acc', 'accelerator'))):
        ax.bar([j + (i - 1) * w for j in x], s[k + '_ns'], w, color=COL[k], label=lab)
    for j, v in enumerate(s.vs_2core): ax.text(j + w, s.acc_ns.iloc[j] + 0.3, '%.2fx' % v, ha='center', fontsize=8, color=INK)
    ax.set_xticks(list(x)); ax.set_xticklabels(['%d taps' % k for k in s.K]); ax.set_title(f'{bits} data')
    ax.set_facecolor(SURF); ax.spines[['top', 'right']].set_visible(False); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
axs[0].set_ylabel('ns per multiply-accumulate (lower is better)'); axs[0].legend(frameon=False, fontsize=8)
fig.text(0.99, 0.01, 'label = speedup of the accelerator over best CPU on 2 cores', ha='right', fontsize=7, color=INK2)
fig.tight_layout(); fig.patch.set_facecolor(SURF)
for ext in ('png', 'pdf'): fig.savefig(os.path.join(FIG, f'fir_speed.{ext}'), dpi=200, facecolor=SURF)
