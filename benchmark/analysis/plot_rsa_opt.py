"""Tables and figures for the optimizations, from the board runs.
    PYTHONPATH=.cache/pylib python3 benchmark/analysis/plot_rsa_opt.py
Writes results/figures/rsa_opt_{gains,models,breakdown}.png|pdf and results/tables/rsa_opt_*.csv|md, hybrid_models.csv|md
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

# RSA_OPT masks: 1 direct limb I/O, 8 direct register driver, 16 overlap
NAME = {0: 'starting point (mbedtls API)', 1: '+ direct limb I/O', 8: '+ direct register driver', 24: '+ overlap'}
SHORT = {0: 'start', 1: 'limb I/O', 8: 'direct driver', 24: 'overlap'}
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

# ---- figure 1: total time after each step ----
w4 = pd.read_csv(os.path.join(RAW, 'rsa_opt_w4a8_latency.csv')); w4_s = w4[w4['mask'] == 24].drop_duplicates('model', keep='last').mean_us.sum() / 1e6
vals = [summ[summ['mask'] == m].total_s.iloc[0] for m in full] + [w4_s]; labs = [SHORT[m] for m in full] + ['4-bit weights']
fig, a = plt.subplots(figsize=(7.5, 4.0), facecolor=SURF); style(a)
a.bar(range(len(vals)), vals, color=RSA_C, width=0.6)
for i, v in enumerate(vals): a.text(i, v + 2.5, '%.0f s' % v, ha='center', fontsize=9)
cpu_s = cpu.loc[ORDER].sum() / 1e6; a.axhline(cpu_s, color=CPU_C, lw=2); a.set_xlim(-0.6, len(vals) + 0.75); a.text(len(vals) + 0.72, cpu_s + 2.5, 'optimized CPU,\n1 core: %.1f s' % cpu_s, ha='right', fontsize=8, color=INK2)
a.set_xticks(range(len(vals))); a.set_xticklabels(labs); a.set_ylabel('inference time, all ten models (s)')
a.set_title('RSA path after each optimization'); fig.tight_layout(); save(fig, 'rsa_opt_gains')

# ---- figure 2: per model, log scale ----
fig, a = plt.subplots(figsize=(10.5, 4.8), facecolor=SURF); style(a); x = np.arange(len(ORDER)); w = 0.2
series = [('cpu_opt_ms', 'optimized CPU', CPU_C), ('ms_mask0', 'RSA, start', BASE_C), ('ms_mask8', 'RSA + direct register driver', '#f2a07a'), ('ms_mask%d' % best, 'RSA, driver + overlap', RSA_C)]
for i, (c, lab, col) in enumerate([s for s in series if s[0] in pm.columns]):
    a.bar(x + (i - 1.5) * w, pm[c], w, color=col, label=lab)
a.set_yscale('log'); a.set_xticks(x); a.set_xticklabels([NAMES[k] for k in ORDER], rotation=25, ha='right', fontsize=8); a.set_ylabel('inference latency (ms, log scale)'); a.legend(frameon=False, fontsize=8, ncol=2)
for i, r in pm.iterrows(): a.text(i + 1.5 * w, r['ms_mask%d' % best] * 1.08, '%.2fx' % r.vs_cpu_opt, ha='center', fontsize=6.5, color=INK2)
a.set_title('Latency per model (label: speed of RSA with driver + overlap vs optimized CPU)')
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
a.set_yticks(ys); a.set_yticklabels(labs, fontsize=7); a.set_xlabel('stage time relative to the starting path of the same model'); a.set_xlim(0, 1.25)
a.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3)
a.set_title('Where the time goes (with overlap the stages run concurrently, so their sum exceeds the wall time)')
fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, 'rsa_opt_breakdown')

# ---- two cores: last re-balancing round per model ----
hy = pd.read_csv(os.path.join(RAW, 'hybrid_latency.csv')); last = hy[hy.kernel == 'hyb']['round'].max()
def hms(k, kern, rd=0): return hy[(hy.model == k) & (hy.kernel == kern) & (hy['round'] == rd)].mean_us.iloc[0] / 1e3
hm = pd.DataFrame([dict(model=NAMES[k], cpu_1core_ms=hms(k, 'cpu1'), cpu_2core_ms=hms(k, 'cpu2'), hybrid_ms=hms(k, 'hyb', last)) for k in ORDER])
hm['vs_1core'] = hm.cpu_1core_ms / hm.hybrid_ms; hm['vs_2core'] = hm.cpu_2core_ms / hm.hybrid_ms
hm.to_csv(os.path.join(TAB, 'hybrid_models.csv'), index=False); md(hm, os.path.join(TAB, 'hybrid_models.md'))
