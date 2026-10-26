"""RSA/MPI-accelerator optimisation study: tables and figures from board measurements.
    PYTHONPATH=.cache/pylib python3 benchmark/analysis/plot_rsa_opt.py
Inputs : results/raw/rsa_opt_latency.csv, rsa_opt_layers.csv, rsa_opt_check.csv (run_rsa_opt.py), cpu_latency.csv (optimised CPU baseline)
Outputs: results/figures/rsa_opt_{gains,models,breakdown}.png|pdf   results/tables/rsa_opt_*.csv|md
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW, FIG, TAB = (os.path.join(ROOT, 'results', d) for d in ('raw', 'figures', 'tables'))
ORDER = ['dnn_l', 'tc8', 'tc14_15', 's', 'm', 'l', 'res8n', 'res8', 'res26n', 'res15p']
NAMES = {'dnn_l': 'DNN-L', 'tc8': 'TC-ResNet8', 'tc14_15': 'TC-ResNet14-1.5', 's': 'DS-CNN-S', 'm': 'DS-CNN-M', 'l': 'DS-CNN-L',
         'res8n': 'res8-narrow', 'res8': 'res8', 'res26n': 'res26-narrow', 'res15p': 'res15p'}
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e1e0d9'
CPU_C, BASE_C, RSA_C = '#2a78d6', '#898781', '#eb6834'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK, 'text.color': INK,
                     'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

# switch bits: 1 direct limb I/O, 2 pre-built weights, 4 no bias add, 8 direct register driver, 16 overlap (CPU work during the multiply)
NAME = {0: 'baseline (mbedtls API, per-call I/O)', 1: '+ direct limb I/O', 2: '+ pre-built weights', 4: '+ no bias add', 7: 'I/O + pre-built + no bias',
        8: '+ direct register driver', 10: 'driver + pre-built', 24: 'driver + overlap', 26: 'driver + overlap + pre-built', 31: 'all switches'}
SHORT = {0: 'baseline', 1: '+limb\nI/O', 2: '+pre-built\nweights', 4: '+no\nbias add', 7: 'I/O+pre-built\n+no bias', 8: '+direct\ndriver', 10: 'driver\n+pre-built', 24: 'driver\n+overlap',
         26: 'driver+overlap\n+pre-built', 31: 'all\nswitches'}
def style(a, grid='y'):
    a.set_facecolor(SURF); a.spines[['top', 'right']].set_visible(False)
    if grid: getattr(a, grid + 'axis').grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
def save(fig, name):
    for ext in ('png', 'pdf'): fig.savefig(os.path.join(FIG, f'{name}.{ext}'), dpi=200, facecolor=SURF)
    plt.close(fig); print('wrote results/figures/%s.png' % name)
def md(df, path):
    cols = list(df.columns); out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows(): out.append('| ' + ' | '.join(('%.2f' % v if isinstance(v, float) and v == v else ('' if isinstance(v, float) else str(v))) for v in r) + ' |')
    open(path, 'w').write('\n'.join(out) + '\n')

lat = pd.read_csv(os.path.join(RAW, 'rsa_opt_latency.csv')).drop_duplicates(['model', 'mask'], keep='last')
chk = pd.read_csv(os.path.join(RAW, 'rsa_opt_check.csv')).drop_duplicates(['model', 'mask', 'clip'], keep='last')
cpu = pd.read_csv(os.path.join(RAW, 'cpu_latency.csv')); cpu = cpu[(cpu.kernel == 'opt') & (cpu.weights == 'flash')].drop_duplicates('model', keep='last').set_index('model')['mean_us']
masks = [m for m in NAME if m in set(lat['mask'])]
full = [m for m in masks if set(lat[lat['mask'] == m].model) >= set(ORDER)]            # variants measured on all ten models
base = lat[lat['mask'] == 0].set_index('model')['mean_us']
lat['speedup_vs_base'] = [base[m] / u for m, u in zip(lat.model, lat.mean_us)]
lat['speedup_vs_cpu_opt'] = [cpu[m] / u for m, u in zip(lat.model, lat.mean_us)]

# ---- summary over all ten models (total inference time) ----
rows = []
for m in full:
    s = lat[lat['mask'] == m]; ex = chk[chk['mask'] == m]
    rows.append(dict(mask=m, variant=NAME[m], total_s=s.mean_us.sum() / 1e6, speedup_vs_baseline=base.loc[ORDER].sum() / s.mean_us.sum(),
                     vs_cpu_opt=cpu.loc[ORDER].sum() / s.mean_us.sum(), bit_exact='%d/%d' % (ex.bit_exact.sum(), len(ex))))
summ = pd.DataFrame(rows); summ.to_csv(os.path.join(TAB, 'rsa_opt_summary.csv'), index=False); md(summ, os.path.join(TAB, 'rsa_opt_summary.md'))
best = int(summ.sort_values('total_s').iloc[0]['mask']); print('best variant:', best, NAME[best])

# ---- per model: baseline, driver, driver+overlap(+pre-built), vs CPU ----
sel = [0, 1, 8, best]; sel = list(dict.fromkeys(m for m in sel if m in full))
pm = pd.DataFrame({'model': ORDER, 'name': [NAMES[k] for k in ORDER], 'cpu_opt_ms': [cpu[k] / 1e3 for k in ORDER]})
for m in sel: pm['ms_mask%d' % m] = [lat[(lat.model == k) & (lat['mask'] == m)].mean_us.iloc[0] / 1e3 for k in ORDER]
pm['speedup_vs_baseline'] = pm['ms_mask0'] / pm['ms_mask%d' % best]; pm['vs_cpu_opt'] = pm['cpu_opt_ms'] / pm['ms_mask%d' % best]
pm.to_csv(os.path.join(TAB, 'rsa_opt_models.csv'), index=False); md(pm.drop(columns=['model']), os.path.join(TAB, 'rsa_opt_models.md'))
lat.sort_values(['model', 'mask']).to_csv(os.path.join(TAB, 'rsa_opt_latency.csv'), index=False)

# ---- figure 1: each switch, then combined ----
fig, a = plt.subplots(figsize=(10.5, 4.4), facecolor=SURF); style(a)
vals = [summ[summ['mask'] == m].speedup_vs_baseline.iloc[0] for m in full]
cols = [BASE_C if m == 0 else (RSA_C if m == best else ('#2a78d6' if m in (1, 2, 4, 8) else '#a9c4ea')) for m in full]
a.bar(range(len(full)), vals, color=cols, width=0.7)
for i, v in enumerate(vals): a.text(i, v + 0.05, '%.2fx' % v, ha='center', fontsize=8)
a.axhline(1.0, color=INK, lw=1, ls='--'); a.set_xticks(range(len(full))); a.set_xticklabels([SHORT[m] for m in full], fontsize=7.5)
a.set_ylabel('speed vs unoptimised RSA path'); a.set_title('RSA/MPI path: each optimisation alone, then combined (all ten models)')
fig.text(0.01, 0.01, 'End-to-end inference with real int8 weights; total inference time summed over the ten models; every run bit-exact vs the numpy simulation.', fontsize=6.5, color=INK2, va='bottom')
fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, 'rsa_opt_gains')

# ---- figure 2: per model, log scale ----
fig, a = plt.subplots(figsize=(10.5, 4.8), facecolor=SURF); style(a); x = np.arange(len(ORDER)); w = 0.2
series = [('cpu_opt_ms', 'optimised CPU', CPU_C), ('ms_mask0', 'RSA, unoptimised', BASE_C), ('ms_mask8', 'RSA + direct register driver', '#f2a07a'), ('ms_mask%d' % best, 'RSA, all optimisations', RSA_C)]
for i, (c, lab, col) in enumerate([s for s in series if s[0] in pm.columns]):
    a.bar(x + (i - 1.5) * w, pm[c], w, color=col, label=lab)
a.set_yscale('log'); a.set_xticks(x); a.set_xticklabels([NAMES[k] for k in ORDER], rotation=25, ha='right', fontsize=8); a.set_ylabel('inference latency (ms, log scale)'); a.legend(frameon=False, fontsize=8, ncol=2)
for i, r in pm.iterrows(): a.text(i + 1.5 * w, r['ms_mask%d' % best] * 1.08, '%.2fx' % r.vs_cpu_opt, ha='center', fontsize=6.5, color=INK2)
a.set_title('Latency per model (label: speed of the fully optimised RSA path vs optimised CPU)')
fig.tight_layout(); save(fig, 'rsa_opt_models')

# ---- figure 3: where the time goes (CPU-busy stages + multiply path; overlapped runs show the wall time) ----
L = pd.read_csv(os.path.join(RAW, 'rsa_opt_layers.csv')).drop_duplicates(['model', 'mask', 'op'], keep='last'); L = L[L.rsa == 1]
parts = [('mul_us', 'multiply path (load, wait, read)', '#6250d6'), ('unpack_us', 'unpack', '#e34948'), ('wbuild_us', 'weight operand build', '#eda100'),
         ('xpack_us', 'activation pack', '#e87ba4'), ('epi_us', 'requant', '#a9c4ea')]
fig, a = plt.subplots(figsize=(10.5, 4.8), facecolor=SURF); style(a, grid='x')
ms = [m for m in (0, 1, 8, best) if m in full]; models = [m for m in ('tc8', 's', 'res8n', 'm')]
ys, labs = [], []
for k, mo in enumerate(models):
    for j, mk in enumerate(ms):
        g = L[(L.model == mo) & (L['mask'] == mk)]; y = k * (len(ms) + 1) + (len(ms) - 1 - j); ys.append(y); labs.append('%s  %s' % (NAMES[mo] if j == 0 else '', SHORT[mk].replace('\n', ' ')))
        left = 0; tot = lat[(lat.model == mo) & (lat['mask'] == mk)].mean_us.iloc[0] / base[mo]
        for c, nm, col in parts:
            v = g[c].sum() / base[mo]; a.barh(y, v, left=left, color=col, height=0.8, label=nm if (k == 0 and j == 0) else None); left += v
        a.text(left + 0.01, y, 'wall %.2f' % tot, va='center', fontsize=7)
a.set_yticks(ys); a.set_yticklabels(labs, fontsize=7); a.set_xlabel('stage time relative to the unoptimised path of the same model'); a.set_xlim(0, 1.25)
a.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3)
a.set_title('Where the time goes (with overlap the stages run concurrently, so their sum exceeds the wall time)')
fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, 'rsa_opt_breakdown')
