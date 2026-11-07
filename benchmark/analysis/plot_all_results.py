"""One figure with every setup: all ten models combined, and each model on its own.
    PYTHONPATH=.cache/pylib python3 benchmark/analysis/plot_all_results.py
Reads results/tables/{rsa_opt_models,lowbit_models,hybrid_models}.csv and results/raw/rsa_opt_latency.csv.
Writes results/figures/all_results.png|pdf
"""
import os
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW, TAB, FIG = (os.path.join(ROOT, 'results', d) for d in ('raw', 'tables', 'figures'))
SURF, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'

# (column, label, color): the five RSA steps are one ordered blue ramp, the three comparisons stand apart
SETUPS = [('ms_mask0', 'RSA, unoptimized', '#86b6ef'),
          ('ms_mask1', '+ direct limb I/O', '#5598e7'),
          ('ms_mask8', '+ direct register driver', '#2a78d6'),
          ('ms_mask24', '+ overlap', '#1c5cab'),
          ('rsa_w4a8_ms', '+ 4-bit weights', '#104281'),
          ('cpu_1core_ms', 'CPU, 1 core', INK2),
          ('hybrid_ms', 'Hybrid', '#eb6834'),
          ('cpu_2core_ms', 'CPU, 2 cores', '#1baf7a')]

opt = pd.read_csv(os.path.join(TAB, 'rsa_opt_models.csv'))
low = pd.read_csv(os.path.join(TAB, 'lowbit_models.csv'))
hyb = pd.read_csv(os.path.join(TAB, 'hybrid_models.csv'))
df = opt.merge(low[['model', 'rsa_w4a8_ms']].rename(columns={'model': 'name'}), on='name') \
        .merge(hyb[['model', 'cpu_1core_ms', 'cpu_2core_ms', 'hybrid_ms']].rename(columns={'model': 'name'}), on='name')
macs = pd.read_csv(os.path.join(RAW, 'rsa_opt_latency.csv')).drop_duplicates('model').set_index('model')['macs']
df['macs'] = df['model'].map(macs)
df = df.sort_values('macs').reset_index(drop=True)      # smallest model at the top
assert len(df) == 10
totals = [df[c].sum() / 1e3 for c, _, _ in SETUPS]

plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 12, 'text.color': INK,
                     'axes.edgecolor': AXIS, 'xtick.color': INK2, 'ytick.color': INK, 'axes.facecolor': SURF, 'figure.facecolor': SURF})
fig = plt.figure(figsize=(13.33, 7.5), dpi=200)
ax1 = fig.add_axes([0.15, 0.13, 0.32, 0.76])
ax2 = fig.add_axes([0.63, 0.13, 0.35, 0.76])

fig.text(0.02, 0.94, 'All 10 models combined', fontsize=17, fontweight='bold', va='center')
fig.text(0.50, 0.94, 'Each model, smallest to largest (log scale)', fontsize=17, fontweight='bold', va='center')


def bar(ax, y, value, h, color, r_px=8):
    """Horizontal bar: square at the baseline, rounded at the data end."""
    bb = ax.get_window_extent(); xr, yr = ax.get_xlim(), ax.get_ylim()
    rx = r_px * abs(xr[1] - xr[0]) / bb.width; ry = r_px * abs(yr[1] - yr[0]) / bb.height
    rx = min(rx, value); y0, y1 = y - h / 2, y + h / 2
    verts = [(0, y0), (value - rx, y0), (value, y0), (value, y0 + ry), (value, y1 - ry), (value, y1), (value - rx, y1), (0, y1), (0, y0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor='none'))


# Left: totals
n = len(SETUPS)
ax1.set_xlim(0, 225); ax1.set_ylim(n - 0.4, -0.6)
for i, ((_, label, color), t) in enumerate(zip(SETUPS, totals)):
    bar(ax1, i, t, 0.56, color)
    ax1.text(t + 3, i, '%.2f s' % t, va='center', fontsize=12.5, fontweight='bold')
ax1.set_yticks(range(n)); ax1.set_yticklabels([s[1] for s in SETUPS], fontsize=12)
ax1.tick_params(axis='y', length=0, pad=8); ax1.tick_params(axis='x', length=0, labelsize=11)
ax1.set_xticks([0, 50, 100, 150, 200]); ax1.grid(axis='x', color=GRID, lw=0.8); ax1.set_axisbelow(True)
for s in ('top', 'right', 'bottom'): ax1.spines[s].set_visible(False)
ax1.spines['left'].set_color(AXIS)

# Right: per model, every setup as a dot on one row
ax2.set_xscale('log'); ax2.set_xlim(24, 80000); ax2.set_ylim(len(df) - 0.4, -0.6)
for i, r in df.iterrows():
    vals = [r[c] for c, _, _ in SETUPS]
    ax2.plot([min(vals), max(vals)], [i, i], color=GRID, lw=1.5, zorder=1, solid_capstyle='round')
    for k, (c, _, color) in enumerate(SETUPS):      # neighbors sit in opposite lanes so close values don't hide each other
        ax2.plot(r[c], i + (-0.19 if k % 2 == 0 else 0.19), 'o', ms=9, mfc=color, mec=SURF, mew=1.2, zorder=2)
ax2.set_yticks(range(len(df)))
ax2.set_yticklabels(list(df['name']), fontsize=12.5)
ax2.set_xticks([100, 1000, 10000]); ax2.set_xticklabels(['100 ms', '1 s', '10 s'], fontsize=11)
ax2.minorticks_off(); ax2.tick_params(axis='y', length=0, pad=8); ax2.tick_params(axis='x', length=0)
ax2.grid(axis='x', color=GRID, lw=0.8); ax2.set_axisbelow(True)
for s in ('top', 'right', 'bottom'): ax2.spines[s].set_visible(False)
ax2.spines['left'].set_color(AXIS)

# Shared key under the plots
handles = [Line2D([], [], marker='o', ls='', ms=10, mfc=c, mec=SURF, label=l) for _, l, c in SETUPS]
fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.5, 0.045), ncol=8, frameon=False, fontsize=12,
           handletextpad=0.1, columnspacing=0.9)


os.makedirs(FIG, exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(FIG, 'all_results.' + ext))
for (_, l, _), t in zip(SETUPS, totals): print('%-30s %7.2f s' % (l, t))
