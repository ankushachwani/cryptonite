"""Master results table as a matplotlib figure -> results/figures/master_table.png (and .pdf).
Cells for runs that have not finished yet show '...'.   PYTHONPATH=.cache/pylib python3 benchmark/analysis/make_table.py
"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(ROOT, 'results', 'raw'); ART = os.path.join(ROOT, 'benchmark', 'export', 'artifacts'); FIG = os.path.join(ROOT, 'results', 'figures')
ORDER = ['dnn_l', 'tc8', 'tc14_15', 's', 'm', 'l', 'res8n', 'res8', 'res26n', 'res15p']
NAME = {'dnn_l': 'DNN-L', 'tc8': 'TC-ResNet8', 'tc14_15': 'TC-ResNet14-1.5', 's': 'DS-CNN-S', 'm': 'DS-CNN-M', 'l': 'DS-CNN-L',
        'res8n': 'res8-narrow', 'res8': 'res8', 'res26n': 'res26-narrow', 'res15p': 'res15p'}
rd = lambda n: pd.read_csv(os.path.join(RAW, n)) if os.path.exists(os.path.join(RAW, n)) else None
lat, rsa = rd('cpu_latency.csv'), rd('rsa_layers.csv')
P = '...'

def f(v, spec):
    return P if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)

rows = []
for k in ORDER:
    m = json.load(open(os.path.join(ART, k + '.json')))
    def L(kern, w, col):
        if lat is None: return None
        s = lat[(lat.model == k) & (lat.kernel == kern) & (lat.weights == w)]
        return s[col].iloc[0] if len(s) else None
    cp = os.path.join(RAW, f'cpu_clips_{k}.csv'); be = acc = lmin = lmax = None
    if os.path.exists(cp):
        c = pd.read_csv(cp); o = c[c.kernel == 'opt']
        if len(o): be, acc = 100 * o.bit_exact.mean(), 100 * (o.board_pred == o.label).mean(); lmin, lmax = o.us.min() / 1e3, o.us.max() / 1e3
    naive, opt, dram = L('naive', 'flash', 'mean_us'), L('opt', 'flash', 'mean_us'), L('opt', 'dram', 'mean_us')
    r = [NAME[k], m['family'], f(m['weights'] / 1e3, '.1f'), f(m['macs'] / 1e6, '.2f'), f(m['blob_bytes'] / 1e3, '.0f'), f(m['arena_bytes'] / 1e3, '.1f'),
         f(100 * m['fp32_acc'], '.2f'), f(100 * m['int8_acc'], '.2f'), f(acc, '.1f'), f(be, '.0f'),
         f(naive / 1e3 if naive else None, '.1f'), f(opt / 1e3 if opt else None, '.1f'), f(dram / 1e3 if dram else None, '.1f') if dram else 'n/a (too big)',
         f(naive / opt if naive and opt else None, '.2f'), f(1000 * opt / m['macs'] if opt else None, '.1f'), f(1e6 / opt if opt else None, '.1f'),
         f(lmax - lmin if lmin is not None else None, '.3f')]
    # RSA best-layer ratio (CPU opt time / RSA packed time; >1 = RSA faster) per bit-width
    for ab in (8, 4, 2):
        v = None
        if rsa is not None:
            s = rsa[(rsa.model == k) & (rsa.ab == ab) & (rsa.fastio == 1) & (rsa.status == 'ok')]
            if len(s): v = float((s.cpu_opt_us / s.packed_us).max())
        r.append(f(v, '.2f'))
    rows.append(r)

cols = ['Model', 'Family', 'Params\n(K)', 'MMACs', 'Flash\n(KB)', 'Act RAM\n(KB)', 'fp32 acc\n(%)', 'int8 acc\n(%)\n3690 clips', 'Board acc\n(%)\n240 hard', 'Bit-exact\n(%)',
        'Naive\n(ms)', 'Optimised\n(ms)', 'Optimised\nDRAM wts\n(ms)', 'Opt vs\nnaive (x)', 'ns/MAC', 'Inf/s', 'Latency\nspread\n(ms)',
        'RSA best\nlayer 8-bit\n(x CPU)', 'RSA best\nlayer 4-bit\n(x CPU)', 'RSA best\nlayer 2-bit\n(x CPU)']
fig, ax = plt.subplots(figsize=(19, 5.6)); ax.axis('off')
t = ax.table(cellText=rows, colLabels=cols, loc='center', cellLoc='center')
t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 2.0)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor('#d0d5dd')
    if r == 0: cell.set_facecolor('#1d2939'); cell.get_text().set_color('white'); cell.get_text().set_fontweight('bold'); cell.set_height(cell.get_height() * 1.9)
    else:
        cell.set_facecolor('#f9fafb' if r % 2 else 'white')
        if c == 0: cell.get_text().set_fontweight('bold'); cell.set_text_props(ha='left')
        if c in (11,): cell.set_facecolor('#dbeafe')
        if c >= 17: cell.set_facecolor('#fee2e2')
widths = [1.75, 1.2, .7, .7, .75, .8, .8, .95, .95, .8, .8, .95, 1.0, .8, .75, .65, .85, 1.1, 1.1, 1.1]
tot = sum(widths)
for c, w in enumerate(widths):
    for r in range(len(rows) + 1): t[r, c].set_width(w / tot)
ax.set_title('Cryptonite KWS model zoo on ESP32-D0WD-V3 (240 MHz, int8, weights in flash unless noted)', fontsize=12, fontweight='bold', pad=14)
fig.text(0.01, 0.02, 'Latency = measured end-to-end, one inference (cycle counter). Board acc is on the 240 deliberately diverse/hard clips, so it is lower than the 3690-clip int8 acc. '
         'RSA columns: CPU time / RSA-packed time for the best packable layer (>1 would mean the RSA path wins); synthetic ab/wb-bit data, bit-exact checked.', fontsize=7, color='#475467')
fig.savefig(os.path.join(FIG, 'master_table.png'), bbox_inches='tight', dpi=170); fig.savefig(os.path.join(FIG, 'master_table.pdf'), bbox_inches='tight')
print('wrote results/figures/master_table.png')
