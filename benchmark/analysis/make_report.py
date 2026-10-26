"""Turn results/raw/*.csv (+ export artifacts) into results/tables/*, results/figures/*.png and results/REPORT.md.

    PYTHONPATH=.cache/pylib python3 benchmark/analysis/make_report.py
"""
import json, os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(ROOT, 'results', 'raw'); TAB = os.path.join(ROOT, 'results', 'tables'); FIG = os.path.join(ROOT, 'results', 'figures')
ART = os.path.join(ROOT, 'benchmark', 'export', 'artifacts')
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
ORDER = ['dnn_l', 'tc8', 'tc14_15', 's', 'm', 'l', 'res8n', 'res8', 'res26n', 'res15p']
LABEL = {'dnn_l': 'DNN-L', 'tc8': 'TC-ResNet8', 'tc14_15': 'TC-ResNet14-1.5', 's': 'DS-CNN-S', 'm': 'DS-CNN-M', 'l': 'DS-CNN-L',
         'res8n': 'res8-narrow', 'res8': 'res8', 'res26n': 'res26-narrow', 'res15p': 'res15p'}
CLASSES = ['silence', 'unknown', 'yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']
plt.rcParams.update({'figure.dpi': 130, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
C = {'naive': '#9aa5b1', 'opt': '#2563eb', 'dram': '#0e9f6e', 'rsa': '#dc2626', 'rsa2': '#f59e0b'}

def md(df, path, floatfmt='%.2f'):
    df.to_csv(path.replace('.md', '.csv'), index=False)
    cols = list(df.columns); lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        lines.append('| ' + ' | '.join((floatfmt % v if isinstance(v, (float, np.floating)) and not pd.isna(v) else ('' if (isinstance(v, float) and pd.isna(v)) else str(v))) for v in r) + ' |')
    open(path, 'w').write('\n'.join(lines) + '\n'); return '\n'.join(lines)

def rd(name):
    p = os.path.join(RAW, name); return pd.read_csv(p) if os.path.exists(p) else None

meta = {k: json.load(open(os.path.join(ART, k + '.json'))) for k in ORDER if os.path.exists(os.path.join(ART, k + '.json'))}
lat, lay = rd('cpu_latency.csv'), rd('cpu_layers.csv')
report = ['# Cryptonite on-board benchmark report', '']

# ------------------------------------------------------------------ 1. model summary
rows = []
for k in ORDER:
    if k not in meta: continue
    m = meta[k]; r = dict(model=LABEL[k], key=k, family=m['family'], params_K=m['weights'] / 1e3, MMACs=m['macs'] / 1e6, flash_blob_KB=m['blob_bytes'] / 1e3,
                          act_RAM_KB=m['arena_bytes'] / 1e3, fp32_acc=100 * m['fp32_acc'], int8_acc=100 * m['int8_acc'])
    if lat is not None:
        for kern, w, col in (('naive', 'flash', 'naive_ms'), ('opt', 'flash', 'opt_ms'), ('opt', 'dram', 'opt_dram_ms')):
            s = lat[(lat.model == k) & (lat.kernel == kern) & (lat.weights == w)]
            if len(s): r[col] = s.mean_us.iloc[0] / 1e3
        s = lat[(lat.model == k) & (lat.kernel == 'opt') & (lat.weights == 'flash')]
        if len(s): r['opt_std_us'] = s.std_us.iloc[0]; r['ns_per_MAC_opt'] = s.ns_per_mac.iloc[0]; r['inf_per_s_opt'] = 1e6 / s.mean_us.iloc[0]
        if 'naive_ms' in r and 'opt_ms' in r: r['opt_vs_naive_x'] = r['naive_ms'] / r['opt_ms']
    cp = os.path.join(RAW, f'cpu_clips_{k}.csv')
    if os.path.exists(cp):
        c = pd.read_csv(cp); o = c[c.kernel == 'opt']
        if len(o):
            r['board_clips'] = len(o); r['bit_exact_pct'] = 100 * o.bit_exact.mean(); r['board_acc_pct'] = 100 * (o.board_pred == o.label).mean()
            r['clip_lat_ms_mean'] = o.us.mean() / 1e3; r['clip_lat_us_std'] = o.us.std(); r['clip_lat_ms_min'] = o.us.min() / 1e3; r['clip_lat_ms_max'] = o.us.max() / 1e3
    rows.append(r)
summ = pd.DataFrame(rows)
md(summ, os.path.join(TAB, 'models_summary.md'))
report += ['## 1. Per-model results (ESP32-D0WD-V3 @ 240 MHz, int8, single inference)', '',
           'Latency = end-to-end `kws_infer` (all ops) from the cycle counter; `opt` = optimised portable-C kernels, `naive` = straightforward loops,',
           '`dram` = weights copied from flash to DRAM (only models whose weights fit). Accuracy = 12-class, official Speech Commands v0.02 test clips never used in training.', '',
           md(summ[[c for c in ['model', 'family', 'params_K', 'MMACs', 'flash_blob_KB', 'act_RAM_KB', 'fp32_acc', 'int8_acc', 'naive_ms', 'opt_ms', 'opt_dram_ms', 'opt_vs_naive_x', 'ns_per_MAC_opt', 'inf_per_s_opt', 'opt_std_us'] if c in summ.columns]], os.path.join(TAB, 'models_latency.md')), '',
           '### Board vs reference on the diverse input subset', '',
           md(summ[[c for c in ['model', 'board_clips', 'bit_exact_pct', 'board_acc_pct', 'clip_lat_ms_mean', 'clip_lat_ms_min', 'clip_lat_ms_max', 'clip_lat_us_std'] if c in summ.columns]], os.path.join(TAB, 'board_clips.md')), '']

if lat is not None and len(summ) and 'opt_ms' in summ:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(summ)); w = 0.27
    ax[0].bar(x - w, summ.get('naive_ms'), w, label='naive C (weights in flash)', color=C['naive'])
    ax[0].bar(x, summ.opt_ms, w, label='optimised C (weights in flash)', color=C['opt'])
    if 'opt_dram_ms' in summ: ax[0].bar(x + w, summ.opt_dram_ms, w, label='optimised C (weights in DRAM)', color=C['dram'])
    ax[0].set_yscale('log'); ax[0].set_xticks(x); ax[0].set_xticklabels(summ.model, rotation=40, ha='right'); ax[0].set_ylabel('latency per inference (ms)'); ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title('On-board latency, all 10 models')
    ax[1].scatter(summ.MMACs, summ.opt_ms, c=C['opt'])
    for _, r in summ.iterrows(): ax[1].annotate(r.model, (r.MMACs, r.opt_ms), fontsize=6, xytext=(3, 3), textcoords='offset points')
    ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel('MMACs'); ax[1].set_ylabel('optimised latency (ms)'); ax[1].set_title('Latency vs work')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'latency.png')); plt.close(fig)
    report += ['![latency](figures/latency.png)', '']

# ------------------------------------------------------------------ 2. where the time goes
def cat(r):
    if r.type == 'conv': return 'depthwise 3x3' if r.dw == 1 else ('pointwise 1x1' if r.kh == 1 and r.kw == 1 else ('1-D conv (k>1)' if r.kh == 1 else 'dense kxk conv'))
    return 'fc' if r.type == 'fc' else 'add / affine / pool+head'
if lay is not None:
    L = lay[(lay.kernel == 'opt') & (lay.weights == 'flash')].copy(); L['cat'] = L.apply(cat, axis=1)
    pv = L.pivot_table(index='model', columns='cat', values='us', aggfunc='sum').reindex([k for k in ORDER if k in L.model.unique()]).fillna(0)
    share = pv.div(pv.sum(1), axis=0) * 100; share.insert(0, 'model', [LABEL[k] for k in share.index]); share['total_ms'] = pv.sum(1).values / 1e3
    macshare = L.pivot_table(index='model', columns='cat', values='macs', aggfunc='sum').reindex(pv.index).fillna(0)
    macshare = macshare.div(macshare.sum(1), axis=0) * 100
    report += ['## 2. Where the time goes (optimised kernels, % of inference time per operator class)', '',
               md(share.reset_index(drop=True), os.path.join(TAB, 'time_share_by_operator.md'), '%.1f'), '',
               'Share of MACs for comparison:', '', md(macshare.reset_index().assign(model=lambda d: d.model.map(LABEL)), os.path.join(TAB, 'mac_share_by_operator.md'), '%.1f'), '']
    fig, ax = plt.subplots(figsize=(8, 3.6)); bottom = np.zeros(len(share)); cols = plt.cm.tab10(np.arange(len(pv.columns)))
    for c, col in zip(pv.columns, cols): ax.bar(range(len(share)), share[c].values, bottom=bottom, label=c, color=col); bottom += share[c].values
    ax.set_xticks(range(len(share))); ax.set_xticklabels(share.model, rotation=40, ha='right'); ax.set_ylabel('% of inference time'); ax.legend(frameon=False, fontsize=7, ncol=2); ax.set_title('Time by operator class (optimised CPU kernels)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'time_by_operator.png')); plt.close(fig); report += ['![time share](figures/time_by_operator.png)', '']

# ------------------------------------------------------------------ 3. RSA primitives
grid, pk, ov = rd('rsa_mul_grid.csv'), rd('rsa_pack_costs.csv'), os.path.join(RAW, 'rsa_overlap.txt')
if grid is not None:
    report += ['## 3. RSA / MPI accelerator primitives (mbedtls `mpi_mul`, hardware path)', '', md(grid, os.path.join(TAB, 'rsa_mul_grid.md')), '']
    sq = grid[grid.bits_a == grid.bits_b]
    fig, ax = plt.subplots(figsize=(5, 3.2)); ax.plot(sq.bits_a, sq.hw_us, 'o-', color=C['rsa'], label='RSA accelerator'); ax.plot(sq.bits_a, sq.sw_us, 's-', color=C['naive'], label='software (CPU)')
    ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xlabel('operand size (bits)'); ax.set_ylabel('multiply latency (us)'); ax.legend(frameon=False); ax.set_title('Big-integer multiply latency')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'mul_latency.png')); plt.close(fig); report += ['![mul](figures/mul_latency.png)', '']
if pk is not None: report += ['Pack / unpack / API costs (per 2048-bit operand):', '', md(pk, os.path.join(TAB, 'rsa_pack_costs.md')), '']
if os.path.exists(ov): report += ['Dual-core overlap (MPI multiplies on one core, optimised CPU conv on the other):', '', '```', open(ov).read().strip(), '```', '']
jit = os.path.join(RAW, 'rsa_jitter.txt')
if os.path.exists(jit): report += ['Call-time jitter: `' + open(jit).read().strip() + '`', '']

# ------------------------------------------------------------------ 4. packed layers
R = rd('rsa_layers.csv')
if R is not None:
    R = R.copy(); ok = R[R.status == 'ok'].copy()
    ok['cfg'] = ok.ab.astype(str) + 'x' + ok.wb.astype(str) + np.where(ok.fastio == 1, '', ' (mbedtls API I/O)')
    ok['ratio'] = ok.cpu_opt_us / ok.packed_us                         # >1 means RSA path faster
    ok['pk_other'] = ok.pk_xpack + ok.pk_unpack + ok.pk_epi
    ok['pipelined_us'] = np.maximum(ok.pk_mul, ok.pk_other)           # projection: async driver overlaps pack/unpack with the multiplier
    ok['ratio_pipelined'] = ok.cpu_opt_us / ok.pipelined_us
    ok['cpu_ns_per_mac'] = 1000 * ok.cpu_opt_us / ok.macs; ok['rsa_ns_per_mac'] = 1000 * ok.packed_us / ok.macs
    ok['mul_share_pct'] = 100 * ok.pk_mul / ok.packed_us
    ok.to_csv(os.path.join(TAB, 'rsa_layers_all.csv'), index=False)
    # per-config / per-model summary
    srows = []
    for (cfg, key), g in ok.groupby(['cfg', 'model']):
        srows.append(dict(config=cfg, model=LABEL[key], layers_packed=len(g), exact=int(g.exact.sum()), cpu_opt_ms=g.cpu_opt_us.sum() / 1e3, packed_ms=g.packed_us.sum() / 1e3,
                          ratio=g.cpu_opt_us.sum() / g.packed_us.sum(), ratio_pipelined=g.cpu_opt_us.sum() / g.pipelined_us.sum(), best_layer_ratio=g.ratio.max(), macs_per_mul=g.macs.sum() / g.nmul.sum(),
                          layers_that_win=int((g.ratio > 1).sum())))
    S = pd.DataFrame(srows); S['_o'] = S.model.map({LABEL[k]: i for i, k in enumerate(ORDER)}); S = S.sort_values(['config', '_o']).drop(columns='_o')
    report += ['## 4. RSA-packed layers vs CPU, layer by layer (same synthetic data, bit-exact check on every layer)', '',
               '`ratio` = CPU-optimised time / RSA-packed time over the packable conv/fc layers (>1 means the RSA path is faster). `ratio_pipelined` = same with pack/unpack hidden behind the multiplier (projection for an async driver).', '',
               md(S, os.path.join(TAB, 'rsa_model_summary.md')), '']
    # whole-model projection with per-layer oracle offload
    proj = []
    if lat is not None and lay is not None:
        for (cfg, key), g in ok.groupby(['cfg', 'model']):
            base = lat[(lat.model == key) & (lat.kernel == 'opt') & (lat.weights == 'flash')]
            if not len(base): continue
            tot = base.mean_us.iloc[0]; lb = lay[(lay.model == key) & (lay.kernel == 'opt') & (lay.weights == 'flash')].set_index('op').us
            forced = tot - sum(lb.get(o, 0) for o in g.op) + g.packed_us.sum()
            sel = g.assign(t_bench=g.op.map(lb)); sel['use'] = np.where(sel.packed_us < sel.t_bench, sel.packed_us, sel.t_bench)
            sel['use_p'] = np.where(sel.pipelined_us < sel.t_bench, sel.pipelined_us, sel.t_bench)
            oracle = tot - sel.t_bench.sum() + sel.use.sum(); oracle_p = tot - sel.t_bench.sum() + sel.use_p.sum()
            proj.append(dict(config=cfg, model=LABEL[key], cpu_ms=tot / 1e3, all_packable_on_RSA_ms=forced / 1e3, forced_speedup=tot / forced, best_of_per_layer_ms=oracle / 1e3,
                             speedup_oracle=tot / oracle, speedup_oracle_pipelined=tot / oracle_p, layers_offloaded=int((sel.packed_us < sel.t_bench).sum()), layers_offloaded_pipelined=int((sel.pipelined_us < sel.t_bench).sum())))
        P = pd.DataFrame(proj)
        if len(P):
            P['_o'] = P.model.map({LABEL[k]: i for i, k in enumerate(ORDER)}); P = P.sort_values(['config', '_o']).drop(columns='_o')
            report += ['### Whole-model projection (built from measured per-layer numbers; not an end-to-end RSA run)', '',
                       '`forced` = every packable layer on the RSA path; `best_of` = each layer uses whichever of CPU / RSA is faster (oracle); `pipelined` = pack/unpack overlapped with the multiplier.', '',
                       md(P, os.path.join(TAB, 'rsa_whole_model_projection.md')), '']
    # figures
    fig, ax = plt.subplots(figsize=(6.4, 4)); mk = {'8x8': 'o', '4x4': 's', '2x2': '^'}
    for cfg, g in ok.groupby('cfg'):
        if 'API' in cfg: continue
        ax.scatter(g.macs_per_mul, g.ratio, s=14, marker=mk.get(cfg, 'o'), label=cfg + ' bit (act x weight)', alpha=.75)
    ax.axhline(1, color='k', lw=.8); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('useful MACs per big-integer multiply'); ax.set_ylabel('CPU time / RSA time  (>1: RSA wins)')
    ax.legend(frameon=False, fontsize=7); ax.set_title('Every packable layer: RSA path vs optimised CPU'); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'rsa_layer_ratio.png')); plt.close(fig)
    b = ok[ok.cfg.str.contains('8x8') & (ok.fastio == 1)]
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for a, cfg in zip(ax, ['8x8', '4x4', '2x2']):
        g = ok[(ok.cfg == cfg)]
        if not len(g): continue
        a.bar(np.arange(3), [g.pk_xpack.sum() / 1e3, g.pk_mul.sum() / 1e3, (g.pk_unpack.sum() + g.pk_epi.sum()) / 1e3], color=[C['rsa2'], C['rsa'], '#7c3aed'])
        a.axhline(g.cpu_opt_us.sum() / 1e3, color=C['opt'], ls='--', lw=1.2, label='CPU optimised (same layers)')
        a.set_xticks(range(3)); a.set_xticklabels(['pack x', 'multiply', 'unpack+requant'], fontsize=7); a.set_title(cfg + '-bit, all 10 models'); a.legend(frameon=False, fontsize=6)
    ax[0].set_ylabel('total ms over all packable layers'); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'rsa_time_breakdown.png')); plt.close(fig)
    report += ['![ratio](figures/rsa_layer_ratio.png)', '', '![breakdown](figures/rsa_time_breakdown.png)', '']
    nof = R[R.status == 'nofit']
    if len(nof): report += ['Layers that cannot be packed at all (kernel span > operand capacity or accumulator overflow):', '', md(nof[['model', 'op', 'ab', 'wb', 'k', 'macs', 'reason']].drop_duplicates(), os.path.join(TAB, 'rsa_nofit.md')), '']

open(os.path.join(ROOT, 'results', 'REPORT.md'), 'w').write('\n'.join(report) + '\n')
print('wrote results/REPORT.md, tables/, figures/')
