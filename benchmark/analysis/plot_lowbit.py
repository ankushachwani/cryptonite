"""4-bit weights on the RSA path: int8 vs w4a8 from the board runs.
    PYTHONPATH=.cache/pylib python3 benchmark/analysis/plot_lowbit.py
Writes results/figures/lowbit_{speed,slots}.png|pdf and results/tables/lowbit_{models,summary}.csv|md
"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW, FIG, TAB, VAR = (os.path.join(ROOT, *p) for p in (('results', 'raw'), ('results', 'figures'), ('results', 'tables'), ('benchmark', 'export', 'variants')))
ORDER = ['dnn_l', 'tc8', 'tc14_15', 's', 'm', 'l', 'res8n', 'res8', 'res26n', 'res15p']
NAMES = {'dnn_l': 'DNN-L', 'tc8': 'TC-ResNet8', 'tc14_15': 'TC-ResNet14-1.5', 's': 'DS-CNN-S', 'm': 'DS-CNN-M', 'l': 'DS-CNN-L',
         'res8n': 'res8-narrow', 'res8': 'res8', 'res26n': 'res26-narrow', 'res15p': 'res15p'}
VARS = [('int8', 'int8 (8-bit weights)'), ('w4a8', 'w4a8 (4-bit weights)')]
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e1e0d9'
COL = {'cpu': '#2a78d6', 'int8': '#898781', 'w4a8': '#eb6834'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK, 'text.color': INK,
                     'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
MASK = 24                                                         # direct driver + overlap

def md(df, path):
    cols = list(df.columns); out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows(): out.append('| ' + ' | '.join(('%.2f' % v if isinstance(v, float) and v == v else ('' if isinstance(v, float) else str(v))) for v in r) + ' |')
    open(path, 'w').write('\n'.join(out) + '\n')
def style(a):
    a.set_facecolor(SURF); a.spines[['top', 'right']].set_visible(False); a.yaxis.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
def save(fig, name):
    for ext in ('png', 'pdf'): fig.savefig(os.path.join(FIG, f'{name}.{ext}'), dpi=200, facecolor=SURF)
    plt.close(fig); print('wrote results/figures/%s.png' % name)

cpu = pd.read_csv(os.path.join(RAW, 'cpu_latency.csv')); cpu = cpu[(cpu.kernel == 'opt') & (cpu.weights == 'flash')].drop_duplicates('model', keep='last').set_index('model')['mean_us']
lat, lay, chk, acc = {}, {}, {}, {}
for v, _ in VARS:
    f = os.path.join(RAW, f'rsa_opt_{v}_latency.csv')
    if not os.path.exists(f): continue
    lat[v] = pd.read_csv(f).drop_duplicates(['model', 'mask'], keep='last'); lay[v] = pd.read_csv(os.path.join(RAW, f'rsa_opt_{v}_layers.csv')).drop_duplicates(['model', 'mask', 'op'], keep='last')
    chk[v] = pd.read_csv(os.path.join(RAW, f'rsa_opt_{v}_check.csv')).drop_duplicates(['model', 'mask', 'clip'], keep='last')
    acc[v] = {k: json.load(open(os.path.join(VAR, v, k + '.json')))['int8_acc' if v == 'int8' else 'acc'] for k in ORDER}
have = [v for v, _ in VARS if v in lat]

def ms(v, k, mask=MASK): return lat[v][(lat[v].model == k) & (lat[v]['mask'] == mask)].mean_us.iloc[0] / 1e3

# ---- per-model table ----
rows = []
for k in ORDER:
    r = dict(model=NAMES[k], cpu_opt_ms=cpu[k] / 1e3)
    for v in have: r['rsa_%s_ms' % v] = ms(v, k); r['acc_%s' % v] = 100 * acc[v][k]
    for v in have:
        if v != 'int8': r['speedup_%s_vs_int8' % v] = ms('int8', k) / ms(v, k)
    for v in have: r['%s_vs_cpu' % v] = cpu[k] / 1e3 / ms(v, k)
    rows.append(r)
pm = pd.DataFrame(rows); pm.to_csv(os.path.join(TAB, 'lowbit_models.csv'), index=False); md(pm, os.path.join(TAB, 'lowbit_models.md'))

# ---- summary over all ten models ----
def tot(v, ks, mask=MASK): return sum(ms(v, k, mask) for k in ks)
sm = pd.DataFrame([dict(variant=v, total_s=tot(v, ORDER) / 1e3, speedup_vs_int8_rsa=tot('int8', ORDER) / tot(v, ORDER), vs_cpu_opt=sum(cpu[k] / 1e3 for k in ORDER) / tot(v, ORDER),
                        mean_acc=100 * np.mean([acc[v][k] for k in ORDER]), bit_exact='%d/%d' % (chk[v][chk[v]['mask'] == MASK].bit_exact.sum(), (chk[v]['mask'] == MASK).sum())) for v in have])
sm.to_csv(os.path.join(TAB, 'lowbit_summary.csv'), index=False); md(sm, os.path.join(TAB, 'lowbit_summary.md'))

# ---- slots: bytes per slot and multiplies per layer ----
sl = []
for v in have:
    L = lay[v][(lay[v]['mask'] == MASK) & (lay[v].rsa == 1)]
    for sb in (1, 2, 3, 4): sl.append(dict(variant=v, slot_bytes=sb, layers=int((L.sb == sb).sum()), multiplies=float(L[L.sb == sb].nmul.sum())))
sl = pd.DataFrame(sl); sl.to_csv(os.path.join(TAB, 'lowbit_slots.csv'), index=False)

# ---- figure 1: latency per model + accuracy ----
fig, ax = plt.subplots(2, 1, figsize=(10.5, 7.2), facecolor=SURF, gridspec_kw={'height_ratios': [3, 2]}); a, b = ax; style(a); style(b)
x = np.arange(len(ORDER)); series = [('cpu', 'optimized CPU (int8)', [cpu[k] / 1e3 for k in ORDER])] + [(v, 'RSA, ' + lab, [ms(v, k) for k in ORDER]) for v, lab in VARS if v in have]
w = 0.8 / len(series)
for i, (c, lab, vals) in enumerate(series): a.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, color=COL[c], label=lab)
a.set_yscale('log'); a.set_xticks(x); a.set_xticklabels([]); a.set_ylabel('inference latency (ms, log scale)'); a.legend(frameon=False, fontsize=7.5, ncol=2)
a.set_title('RSA path, driver + overlap: int8 vs 4-bit weights (board measurements)')
for i, k in enumerate(ORDER):
    best = have[-1]; a.text(x[i] + (len(series) - 1) / 2 * w, ms(best, k) * 1.08, '%.2fx' % (cpu[k] / 1e3 / ms(best, k)), ha='center', fontsize=6.5, color=INK2)
for i, v in enumerate(have): b.bar(x + (i - (len(have) - 1) / 2) * (0.8 / len(have)), [100 * acc[v][k] for k in ORDER], 0.8 / len(have), color=COL[v], label=v)
b.set_xticks(x); b.set_xticklabels([NAMES[k] for k in ORDER], rotation=25, ha='right', fontsize=8); b.set_ylabel('test accuracy (%)'); b.set_ylim(0, 100)
b.set_title('Accuracy of the same models (4-bit after training, no retraining)')
fig.text(0.01, 0.005, 'Labels on the top plot: speed of the 4-bit models vs the optimized CPU kernel (int8).', fontsize=6.5, color=INK2, va='bottom')
fig.tight_layout(rect=(0, 0.02, 1, 1)); save(fig, 'lowbit_speed')

# ---- figure 2: how the packed multiplies change (slot width) ----
fig, a = plt.subplots(figsize=(7.5, 3.8), facecolor=SURF); style(a); w = 0.8 / len(have)
for i, v in enumerate(have):
    d = sl[sl.variant == v]; a.bar(d.slot_bytes + (i - (len(have) - 1) / 2) * w, d.multiplies / 1e3, w, color=COL[v], label=v)
a.set_xticks([1, 2, 3, 4]); a.set_xlabel('slot width chosen by the planner (bytes)'); a.set_ylabel('accelerator multiplies per inference (thousands, all ten models)'); a.legend(frameon=False)
a.set_title('Narrower operands let the planner pick narrower slots'); fig.tight_layout(); save(fig, 'lowbit_slots')
print(sm.to_string()); print(pm.to_string())
