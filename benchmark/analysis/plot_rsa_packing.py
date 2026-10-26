"""Results figures for the RSA/MPI-accelerator packing path, all from board measurements in results/raw/.
    PYTHONPATH=.cache/pylib python3 benchmark/analysis/plot_rsa_packing.py
-> results/figures/rsa_packing_{latency,layers,breakdown,bitwidth,primitives,clips}.png/.pdf
   results/tables/rsa_packing_{latency,layers,breakdown,bitwidth,mul_grid,pack_costs,clips}.csv
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW, FIG, TAB = (os.path.join(ROOT, 'results', d) for d in ('raw', 'figures', 'tables'))
ORDER = ['dnn_l', 'tc8', 'tc14_15', 's', 'm', 'l', 'res8n', 'res8', 'res26n', 'res15p']
NAMES = {'dnn_l': 'DNN-L', 'tc8': 'TC-ResNet8', 'tc14_15': 'TC-ResNet14-1.5', 's': 'DS-CNN-S', 'm': 'DS-CNN-M', 'l': 'DS-CNN-L',
         'res8n': 'res8-narrow', 'res8': 'res8', 'res26n': 'res26-narrow', 'res15p': 'res15p'}
SURF, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
CPU_C, RSA_C = '#2a78d6', '#eb6834'
PARTS = [('mul_us', 'MPI multiply', '#6250d6'), ('unpack_us', 'bias + unpack', '#e34948'), ('wbuild_us', 'weight operand build', '#eda100'),
         ('packepi_us', 'activation pack + requant', '#e87ba4'), ('cpu_side_us', 'layers left on CPU', '#008300')]          # same as rsa_e2e.png (b)
CFGS = [('8/8', 0, '8-bit, mbedtls API I/O', '#f2a07a', 'o'), ('8/8', 1, '8-bit, direct limb I/O', '#eb6834', 's'),
        ('4/4', 1, '4-bit, direct limb I/O', '#b94a1c', 'D'), ('2/2', 1, '2-bit, direct limb I/O', '#7a2e0e', '^')]               # validated ordinal ramp
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK, 'text.color': INK,
                     'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})

def style(a, grid='x'):
    a.set_facecolor(SURF); a.spines[['top', 'right']].set_visible(False)
    if grid: getattr(a, grid + 'axis').grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
def note(fig, lines, y=0.005):
    fig.text(0.01, y, '\n'.join(lines), fontsize=6.5, color=INK2, va='bottom')
def save(fig, name):
    for ext in ('png', 'pdf'): fig.savefig(os.path.join(FIG, f'rsa_packing_{name}.{ext}'), dpi=200, facecolor=SURF)
    plt.close(fig); print('wrote', f'results/figures/rsa_packing_{name}.png')
def fmt_ms(us):
    return '%.1f s' % (us / 1e6) if us >= 1e6 else ('%.0f ms' % (us / 1e3) if us >= 1e4 else '%.1f ms' % (us / 1e3))
def ltype(r):
    if r['type'] == 'fc': return 'FC'
    if int(r['dw']): return 'depthwise %sx%s' % (r['kh'], r['kw'])
    if str(r['in']).endswith('x1'): return 'first conv %sx%s' % (r['kh'], r['kw'])
    return '%sx%s conv' % (r['kh'], r['kw'])

lat = pd.read_csv(os.path.join(RAW, 'rsa_e2e_latency.csv')).drop_duplicates('model', keep='last').set_index('model').loc[ORDER]
lay = pd.read_csv(os.path.join(RAW, 'rsa_e2e_layers.csv')).drop_duplicates(['model', 'op'], keep='last')
cpul = pd.read_csv(os.path.join(RAW, 'cpu_layers.csv'))
cpul = cpul[(cpul.kernel == 'opt') & (cpul.weights == 'flash')].drop_duplicates(['model', 'op'], keep='last')[['model', 'op', 'us']].rename(columns={'us': 'cpu_opt_us'})
study = pd.read_csv(os.path.join(RAW, 'rsa_layers.csv'))
grid = pd.read_csv(os.path.join(RAW, 'rsa_mul_grid.csv'))
pk = pd.read_csv(os.path.join(RAW, 'rsa_pack_costs.csv'))

# ---- 1. whole-model latency ------------------------------------------------------------------------------------------------
t1 = pd.DataFrame({'model': ORDER, 'name': [NAMES[k] for k in ORDER], 'cpu_opt_ms': lat['cpu_opt_us'].values / 1e3, 'rsa_ms': lat['mean_us'].values / 1e3,
                   'rsa_std_ms': lat['std_us'].values / 1e3, 'reps': lat['reps'].values, 'speed_vs_cpu': lat['speedup_vs_cpu_opt'].values,
                   'layers_on_rsa': lat['layers_rsa'].values, 'layers_on_cpu': lat['layers_cpu'].values, 'macs': lat['macs'].values})
t1.to_csv(os.path.join(TAB, 'rsa_packing_latency.csv'), index=False)
fig, a = plt.subplots(figsize=(8.5, 5.6), facecolor=SURF); style(a)
y = np.arange(len(ORDER))[::-1]; h = 0.36
a.barh(y + h / 2 + 0.02, t1.cpu_opt_ms, h, color=CPU_C, label='optimised CPU (baseline)')
a.barh(y - h / 2 - 0.02, t1.rsa_ms, h, color=RSA_C, label='RSA accelerator (Kronecker packing, unoptimised)')
for yi, r in zip(y, t1.itertuples()):
    a.text(r.cpu_opt_ms * 1.1, yi + h / 2 + 0.02, fmt_ms(r.cpu_opt_ms * 1e3), va='center', fontsize=7, color=INK2)
    a.text(r.rsa_ms * 1.1, yi - h / 2 - 0.02, '%s  (%.3fx, %d of %d conv/fc layers on RSA)' % (fmt_ms(r.rsa_ms * 1e3), r.speed_vs_cpu, r.layers_on_rsa, r.layers_on_rsa + r.layers_on_cpu),
           va='center', fontsize=7, color=INK2)
a.set_xscale('log'); a.set_xlim(30, 3e6); a.set_yticks(y); a.set_yticklabels(t1.name); a.tick_params(axis='y', length=0)
a.set_xticks([1e2, 1e3, 1e4, 1e5]); a.set_xticklabels(['0.1 s', '1 s', '10 s', '100 s']); a.set_xlabel('latency per inference (log scale)')
a.legend(loc='upper center', bbox_to_anchor=(0.45, -0.11), ncol=2, frameon=False, fontsize=8)
a.set_title('Whole-model latency on the ESP32: RSA packing path vs optimised CPU')
note(fig, ['Board measurements, 240 MHz, int8 models, weights in flash, 1 warm-up + 3 timed inferences (RSA) / 20-200 (CPU). Ratio = CPU time / RSA time.',
           'RSA path unoptimised: public mbedtls read/write_binary I/O, weight operands rebuilt for every multiply, no CPU overlap. Unpackable layers, add, affine, GAP+FC run on the CPU.'])
fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, 'latency')

# ---- 2. per-layer results ----------------------------------------------------------------------------------------------------
L = lay[lay.type.isin(['conv', 'fc'])].merge(cpul, on=['model', 'op'], how='left')
L['layer'] = L.apply(ltype, axis=1); L['rsa'] = L['rsa'].fillna(0).astype(int)
L['macs_per_mul'] = np.where(L.rsa == 1, L.macs / L.nmul.replace(0, np.nan), np.nan)
L['speed_vs_cpu'] = L.cpu_opt_us / L.us
cols = ['model', 'op', 'layer', 'in', 'out', 'macs', 'rsa', 'us', 'cpu_opt_us', 'speed_vs_cpu', 'nmul', 'macs_per_mul', 'sb', 'Cg', 'Lt', 'Tn', 'No',
        'mul_us', 'unpack_us', 'wbuild_us', 'xpack_us', 'epi_us']
L[cols].to_csv(os.path.join(TAB, 'rsa_packing_layers.csv'), index=False)
SHOW = ['dnn_l', 'tc8', 's', 'res8n']
fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.6), facecolor=SURF, gridspec_kw={'height_ratios': [1, 2.2]})
for a, key in zip([axs[0, 0], axs[1, 0], axs[0, 1], axs[1, 1]], ['dnn_l', 'tc8', 'res8n', 's']):
    style(a); d = L[L.model == key].sort_values('op'); yy = np.arange(len(d))[::-1]
    a.barh(yy + 0.19, d.cpu_opt_us / 1e3, 0.34, color=CPU_C, label='optimised CPU')
    a.barh(yy - 0.19, d.us / 1e3, 0.34, color=RSA_C, label='RSA path (layer on RSA)')
    xmax = d.us.max() / 1e3
    for yi, r in zip(yy, d.itertuples()):
        if r.rsa == 1:
            txt = '%s  |  %d mul, %.0f MAC/mul  |  sb=%d Cg=%d Lt=%d Tn=%d No=%d' % (fmt_ms(r.us), r.nmul, r.macs_per_mul, r.sb, r.Cg, r.Lt, r.Tn, r.No)
        else:
            txt = '%s  |  on CPU (not packable)' % fmt_ms(r.us)
        a.text(r.us / 1e3 + xmax * 0.015, yi - 0.19, txt, va='center', fontsize=6, color=INK2)
    a.set_xlim(0, xmax * 2.95); a.set_yticks(yy); a.tick_params(axis='y', length=0)
    a.set_yticklabels(['op %d  %s  %s' % (r.op, r.layer, r['in']) for _, r in d.iterrows()], fontsize=7)
    a.set_xlabel('time per inference (ms)'); a.set_title(NAMES[key], fontsize=9.5)
h_, l_ = axs[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, loc='upper right', bbox_to_anchor=(0.99, 0.995), ncol=2, frameon=False, fontsize=8)
fig.suptitle('Per-layer RSA results: time, multiplies, MACs per multiply and packing config', x=0.01, ha='left', fontweight='bold', fontsize=10.5)
note(fig, ['Board, 8-bit int8 models, RSA path unoptimised (times include weight operand rebuild). Each panel has its own time scale. All 10 models: results/tables/rsa_packing_layers.csv.',
           'Packing config chosen by the planner: sb = slot bytes per digit, Cg = input channels per operand, Lt = slots per channel strip, Tn = output positions per multiply, No = output channels per multiply.'])
fig.tight_layout(rect=(0, 0.045, 1, 0.97)); save(fig, 'layers')

# ---- 3. absolute time breakdown ------------------------------------------------------------------------------------------------
B = pd.DataFrame({'model': ORDER, 'name': [NAMES[k] for k in ORDER], 'total_ms': lat['mean_us'].values / 1e3,
                  'mul_us': lat['rsa_mul_us'].values, 'unpack_us': lat['rsa_unpack_us'].values, 'wbuild_us': lat['rsa_wbuild_us'].values,
                  'packepi_us': (lat['rsa_xpack_us'] + lat['rsa_epi_us']).values, 'cpu_side_us': lat['cpu_side_us'].values, 'nmul': lat['rsa_nmul'].values})
B['other_us'] = B.total_ms * 1e3 - B[[p[0] for p in PARTS]].sum(axis=1)          # malloc/free, loop overhead, timer granularity
B.assign(**{c.replace('_us', '_ms'): B[c] / 1e3 for c in [p[0] for p in PARTS] + ['other_us']}).drop(columns=[p[0] for p in PARTS] + ['other_us']) \
 .to_csv(os.path.join(TAB, 'rsa_packing_breakdown.csv'), index=False)
groups = [[k for k in ORDER if lat.loc[k, 'mean_us'] < 5e6], [k for k in ORDER if lat.loc[k, 'mean_us'] >= 5e6]]
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=SURF)
for a, g, ttl in zip(axs, groups, ['(a) Models under 5 s on the RSA path', '(b) Models over 5 s on the RSA path']):
    style(a); d = B.set_index('model').loc[g]; yy = np.arange(len(g))[::-1]; left = np.zeros(len(g)); unit = 1e3 if ttl.startswith('(a)') else 1e6
    span = d.total_ms.max() * 1e3 / unit * 1.13
    for col, name, colr in PARTS:
        v = d[col].values / unit
        a.barh(yy, v, 0.62, left=left, color=colr, label=name, edgecolor=SURF, linewidth=1.5)
        for yi, l0, vi, tot in zip(yy, left, v, d.total_ms.values * 1e3 / unit):
            if vi >= 0.075 * span: a.text(l0 + vi / 2, yi, ('%.0f' if unit == 1e3 else '%.1f') % vi, ha='center', va='center', fontsize=7, color=INK)
        left += v
    for yi, tot in zip(yy, d.total_ms.values * 1e3 / unit):
        a.text(tot * 1.01, yi, ('%.0f ms' if unit == 1e3 else '%.1f s') % tot, va='center', fontsize=7.5, color=INK2)
    a.set_yticks(yy); a.set_yticklabels(d.name); a.tick_params(axis='y', length=0)
    a.set_xlim(0, d.total_ms.max() * 1e3 / unit * 1.13); a.set_xlabel('time per inference (%s)' % ('ms' if unit == 1e3 else 's')); a.set_title(ttl)
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower center', bbox_to_anchor=(0.5, 0.075), ncol=5, frameon=False, fontsize=8)
fig.suptitle('RSA path time breakdown per inference (absolute)', x=0.01, ha='left', fontweight='bold', fontsize=10.5)
note(fig, ['Board, 8-bit, unoptimised RSA path, mean of 3 timed inferences. Segment labels in ms (a) / s (b); narrow segments unlabelled. Bar end = measured whole-inference time;',
           'the small gap after the last segment is untimed overhead (per-layer buffer malloc/free, loops). Weight operand build would be done offline in an optimised implementation.'])
fig.tight_layout(rect=(0, 0.13, 1, 0.95)); save(fig, 'breakdown')

# ---- 4. bit-width results from the layer study ---------------------------------------------------------------------------------
S = study[study.status == 'ok'].copy()
keys = [(b, f) for b, f, *_ in CFGS]
common = S.groupby(['model', 'op']).apply(lambda g: set(zip(g.bits, g.fastio)) >= set(keys)).reset_index(name='all4')
S = S.merge(common, on=['model', 'op']); S = S[S.all4]
W = S.groupby(['model', 'bits', 'fastio']).agg(layers=('op', 'count'), cpu_opt_us=('cpu_opt_us', 'sum'), packed_us=('packed_us', 'sum'),
                                                 nmul=('nmul', 'sum'), macs=('macs', 'sum'), best_layer_ratio=('cpu_opt_us', lambda s: 0)).reset_index()
br = S.assign(r=S.cpu_opt_us / S.packed_us).groupby(['model', 'bits', 'fastio']).r.max().rename('best_layer_ratio')
W = W.drop(columns='best_layer_ratio').merge(br, on=['model', 'bits', 'fastio'])
W['ratio'] = W.cpu_opt_us / W.packed_us; W['macs_per_mul'] = W.macs / W.nmul
W.to_csv(os.path.join(TAB, 'rsa_packing_bitwidth.csv'), index=False)
fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.0), facecolor=SURF, sharey=True)
yy = {k: i for i, k in enumerate(ORDER[::-1])}
for a, col, xl, ttl in [(axs[0], 'packed_us', 'packed time of the common layers (ms, log scale)', '(a) RSA packed time'),
                        (axs[1], 'ratio', 'speed vs optimised CPU on the same layers (log scale, 1.0 = CPU)', '(b) Speed relative to the optimised CPU')]:
    style(a)
    for j, (b, f, name, colr, mk) in enumerate(CFGS):
        d = W[(W.bits == b) & (W.fastio == f)].set_index('model').reindex(ORDER)
        v = d[col] / (1e3 if col == 'packed_us' else 1)
        a.scatter(v, [yy[k] + (j - 1.5) * 0.15 for k in ORDER], s=34, color=colr, marker=mk, label=name, zorder=3, edgecolor=SURF, linewidth=0.8)
    if col == 'packed_us':
        c = W[(W.bits == '8/8') & (W.fastio == 1)].set_index('model').reindex(ORDER)
        a.scatter(c.cpu_opt_us / 1e3, [yy[k] for k in ORDER], s=60, marker='|', color=CPU_C, label='optimised CPU, same layers', zorder=3, linewidth=2)
    else:
        a.axvline(1.0, color=CPU_C, lw=1.2, ls='--'); a.text(0.95, len(ORDER) - 0.45, 'optimised CPU = 1.0x', color=CPU_C, fontsize=7.5, va='bottom', ha='right')
        for k in ORDER:
            v2 = W[(W.model == k) & (W.bits == '2/2') & (W.fastio == 1)].ratio.values[0]
            a.text(v2 * 1.12, yy[k] + 0.225, '%.2fx' % v2, fontsize=6.5, color=INK2, va='center')
        a.set_xlim(0.015, 2.0)
    a.set_xscale('log'); a.set_xlabel(xl); a.set_title(ttl); a.tick_params(axis='y', length=0)
axs[0].set_yticks(list(yy.values())); axs[0].set_yticklabels([NAMES[k] for k in yy])
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower center', bbox_to_anchor=(0.5, 0.085), ncol=5, frameon=False, fontsize=8)
fig.suptitle('Layer study: RSA packed layers at 8 / 4 / 2-bit, direct limb I/O vs mbedtls API I/O', x=0.01, ha='left', fontweight='bold', fontsize=10.5)
note(fig, ['Board, per-layer study (RSA_LAYERS): every packable conv/fc layer, summed over the layers packable in all four configs; weight operands pre-built (untimed). 4/2-bit and 8-bit use synthetic',
           'weights/activations of the real layer shapes (models not trained below 8 bit); every layer bit-exact vs CPU. Big layers measured on a prefix of output channels and scaled. Labels in (b): 2-bit ratio.'])
fig.tight_layout(rect=(0, 0.14, 1, 0.95)); save(fig, 'bitwidth')

# ---- 5. multiply and pack primitives -------------------------------------------------------------------------------------------
sq = grid[grid.bits_a == grid.bits_b].sort_values('bits_a')
grid.to_csv(os.path.join(TAB, 'rsa_packing_mul_grid.csv'), index=False); pk.to_csv(os.path.join(TAB, 'rsa_packing_pack_costs.csv'), index=False)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=SURF)
style(a1, 'y')
a1.plot(sq.bits_a, sq.hw_us, color=RSA_C, lw=2, marker='o', ms=5, label='MPI accelerator (mbedtls_mpi_mul_mpi)')
a1.plot(sq.bits_a, sq.sw_us, color=CPU_C, lw=2, marker='o', ms=5, label='software schoolbook multiply on the CPU')
for r in sq.itertuples():
    if r.bits_a in (512, 1024, 2048): a1.annotate('%.2fx' % r.speedup, (r.bits_a, r.hw_us), textcoords='offset points', xytext=(0, -13), ha='center', fontsize=7, color=INK2)
a1.text(2048, sq.hw_us.iloc[-1] + 12, '%.0f us' % sq.hw_us.iloc[-1], ha='right', fontsize=7.5, color=INK2)
a1.text(2048, sq.sw_us.iloc[-1] + 10, '%.0f us' % sq.sw_us.iloc[-1], ha='right', fontsize=7.5, color=INK2)
a1.set_xscale('log', base=2); a1.set_xticks(sq.bits_a); a1.set_xticklabels(sq.bits_a, fontsize=7); a1.minorticks_off(); a1.set_xlabel('operand size (bits, both operands; log scale)'); a1.set_ylabel('latency per multiply (us)')
a1.set_ylim(0, sq.sw_us.max() * 1.12); a1.legend(loc='upper left', frameon=False, fontsize=8)
a1.set_title('(a) Big-integer multiply: accelerator vs software')
P = pk.dropna(subset=['slot_bytes']).copy(); P['slot_bytes'] = P.slot_bytes.astype(int)
comps = [('read_binary_us', 'bytes -> big int (read_binary)', '#1baf7a'), ('write_binary_us', 'big int -> bytes (write_binary)', '#eda100'),
         ('extract_acc_us', 'extract slots + accumulate', '#e87ba4'), ('widen_us', 'widen bytes into slots', '#6250d6')]
style(a2, 'y'); x = np.arange(len(P)); w = 0.19
for j, (col, name, colr) in enumerate(comps):
    xs = x + (j - 1.5) * (w + 0.02); a2.bar(xs, P[col], w, color=colr, label=name)
    for xi, v in zip(xs, P[col]): a2.text(xi, v + 0.4, '%.0f' % v, ha='center', fontsize=6.5, color=INK2)
bias = pk.bias_add_2048bit_us.dropna()
a2.set_xticks(x); a2.set_xticklabels(['%d B slots\n(%d slots)' % (r.slot_bytes, r.slots) for r in P.itertuples()]); a2.set_ylabel('us per 2048-bit operand')
a2.set_ylim(0, P[[c for c, *_ in comps]].values.max() * 1.45); a2.legend(loc='upper center', ncol=2, frameon=False, fontsize=7.5)
a2.set_title('(b) Pack / unpack primitive costs per operand')
note(fig, ['Board, RSA_CHAR: 30 multiplies per size (software 3-10), all results checked equal. 2048-bit operand = 256 bytes. Bias add (one 2048-bit mbedtls_mpi_add_mpi): %.1f us.' % bias.iloc[0] if len(bias) else '',
           'read/write_binary are the public mbedtls conversion calls used by the unoptimised path; the direct limb I/O variant in the layer study skips them.'])
fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, 'primitives')

# ---- 6. clip runs: bit-exactness and agreement ---------------------------------------------------------------------------------
rows = []
for k in ORDER:
    rc = pd.read_csv(os.path.join(RAW, f'rsa_e2e_clips_{k}.csv'))
    cc = pd.read_csv(os.path.join(RAW, f'cpu_clips_{k}.csv')); cc = cc[cc.kernel == 'opt'].drop_duplicates('clip', keep='last').set_index('clip')
    cpred = cc['board_pred'].reindex(rc['clip'].values).values
    agree = rc.board_pred.values == cpred
    cpu_same = (cpred == rc.label.values).mean()
    rows.append(dict(model=k, name=NAMES[k], clips=len(rc), bit_exact_pct=100 * rc.bit_exact.mean(), same_pred_as_cpu_pct=100 * agree.mean(),
                     acc_rsa_pct=100 * (rc.board_pred == rc.label).mean(), acc_cpu_same_clips_pct=100 * cpu_same, mean_latency_ms=rc.us.mean() / 1e3))
C = pd.DataFrame(rows); C.to_csv(os.path.join(TAB, 'rsa_packing_clips.csv'), index=False)
fig, a = plt.subplots(figsize=(9.5, 4.0), facecolor=SURF); a.axis('off')
hdr = ['model', 'clips run', 'bit-exact\nvs CPU', 'same prediction\nas CPU', 'accuracy, RSA\n(these clips)', 'accuracy, CPU\n(same clips)', 'mean latency\nper clip']
cell = [[r.name, '%d' % r.clips, '%.0f%%' % r.bit_exact_pct, '%.0f%%' % r.same_pred_as_cpu_pct, '%.1f%%' % r.acc_rsa_pct, '%.1f%%' % r.acc_cpu_same_clips_pct,
         fmt_ms(r.mean_latency_ms * 1e3)] for r in C.itertuples()]
cell.append(['all models', '%d' % C.clips.sum(), '%.0f%%' % (100 * (C.bit_exact_pct * C.clips).sum() / C.clips.sum() / 100), '%.0f%%' % ((C.same_pred_as_cpu_pct * C.clips).sum() / C.clips.sum()), '', '', ''])
t = a.table(cellText=cell, colLabels=hdr, loc='upper center', cellLoc='center', colLoc='center')
t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.32)
for (i, j), c in t.get_celld().items():
    c.set_edgecolor(GRID); c.set_linewidth(0.6); c.set_facecolor(SURF)
    if i == 0: c.set_text_props(color=INK2, fontsize=7.5); c.set_height(c.get_height() * 1.6)
    if i == len(cell): c.set_text_props(fontweight='bold')
    if j == 0 and i > 0: c.set_text_props(ha='left'); c._loc = 'left'
a.set_title('RSA path on real clips: correctness and accuracy', loc='left', fontweight='bold', fontsize=10.5)
note(fig, ['Board, 8-bit RSA path, clips from the 240-clip diverse board subset (same order as the CPU baseline); slow models capped at ~10 min of clips. Bit-exact = all 12 output logits identical',
           'to the numpy int8 reference. Accuracy on this deliberately hard subset is not the model accuracy (quote the 3,690-clip eval); it is shown only to confirm RSA = CPU on the same clips.'])
fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, 'clips')
