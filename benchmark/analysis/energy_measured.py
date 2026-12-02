"""Measured energy (the energy mode in rsa_bench.cpp): ESP32 powered from the Raspberry Pi's 3.3 V header pin, current read from the Pi's PMIC.
    python3 benchmark/analysis/energy_measured.py [--trace results/raw/energy_trace.csv] [--timeline results/raw/energy_timeline.txt]
                                                  [--anchor-trace results/raw/energy_trace_bootfail.csv] [--pi-window 486,515]
The trace is the Pi's whole 3V3 rail: the Pi's own draw plus the ESP32 board. The Pi's own draw is read from a stretch with the wires removed
(--pi-window, seconds into the trace; default: from 2 s after the wires come off to the end of the trace).
The board's timeline (start of each phase in ms since boot) is placed on the trace in one of two ways:
  - the power-up is in the trace: phase starts are at power-up + d + start_ms/1000, d found by maximizing the contrast between phases and gaps;
  - the board was already running when the trace started (the run in results/raw): --anchor-trace is an earlier trace in which the board's
    boot and its first phases are visible. Round 0's phase edges are fitted there (round 0's start is extrapolated from the saved rounds, which
    repeat every ~98.5 s to within 0.1 s), which gives the wall-clock time of the board's millis() = 0; the offset is then refined by +-1 s on
    the main trace. Without the anchor the offset is only known up to a whole phase slot (~12 s), since every round has the same pattern.
Each phase is averaged with 1 s trimmed at the start and 0.5 s at the end, and compared with the idle gaps on both sides of it.
Per phase: board current (minus the Pi's draw), extra current over idle, and energy per clip / inference = 3.3 V-rail voltage x current x time
per iteration (time from the board's own count in that phase). Writes results/tables/energy_measured.csv.
"""
import argparse, os, re
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, 'results', 'raw')
p = argparse.ArgumentParser(); p.add_argument('--trace', default=os.path.join(RAW, 'energy_trace.csv'))
p.add_argument('--timeline', default=os.path.join(RAW, 'energy_timeline.txt'))
p.add_argument('--anchor-trace', default=os.path.join(RAW, 'energy_trace_bootfail.csv'), help="'' if the power-up is in --trace")
p.add_argument('--anchor-file', default='', help='from energy_ctl.py start: board_zero_epoch=.. usb_out_epoch=.. (takes precedence over --anchor-trace)')
p.add_argument('--anchor-secs', type=float, default=30, help='fit round 0 in the last this-many seconds of the anchor trace')
p.add_argument('--pi-window', default='486,515', help="a,b seconds into --trace with the wires off; '' = after the wires come off")
p.add_argument('--offset-search', type=float, default=0.5, help='with --anchor-file: search the offset this many s either side (the board clock drifts on long runs)')
p.add_argument('--out', default=os.path.join(ROOT, 'results', 'tables', 'energy_measured.csv')); args = p.parse_args()

tr = pd.read_csv(args.trace); T0 = tr.t.values[0]; t = tr.t.values - T0; ma = tr.ma.values; V = tr.mv.median() / 1000
ev = [dict(re.findall(r'(\w+)=(\S+)', l)) for l in open(args.timeline) if l.startswith('E ')]
tl = pd.DataFrame(ev).astype({'round': int, 'start_ms': float, 'dur_ms': float, 'iters': int, 'per_us': float, 'ok': int})


def win_mean(a, b):
    m = (t >= a) & (t < b); return ma[m].mean() if m.any() else np.nan


def binned(tt, x, fs=100):                        # 10 ms bins, for template matching
    idx = ((tt - tt[0]) * fs).astype(int); n = idx[-1] + 1
    return np.bincount(idx, x, n) / np.maximum(np.bincount(idx, None, n), 1)


def corr(sig, wins, fs=100):                      # correlation of a signal with an on/off template (1 inside the windows)
    tpl = np.zeros(len(sig))
    for a, b in wins:
        ia, ib = max(int(a * fs), 0), min(int(b * fs), len(sig))
        if ib > ia: tpl[ia:ib] = 1
    x = sig - sig.mean(); tpl = tpl - tpl.mean(); den = np.sqrt((tpl ** 2).sum() * (x ** 2).sum())
    return (tpl * x).sum() / den if den > 0 else -1


# when the board is on: 0.5 s running mean more than 15 mA above the Pi's own level
k = max(1, int(0.5 / np.median(np.diff(t)))); rm = np.convolve(ma, np.ones(k) / k, mode='same')
# the Pi's own level: from --pi-window if given, else the lowest stretch of the trace (with USB and wires both on, the board's regulator
# feeds part of the Pi's rail and the trace drops below the Pi's level, so give --pi-window for such runs)
pi_lo = win_mean(*(float(x) for x in args.pi_window.split(','))) if args.pi_window else np.percentile(rm, 2)
hi = rm > pi_lo + 15
usb_out = float(dict(re.findall(r'(\w+)=(\S+)', open(args.anchor_file).read()))['usb_out_epoch']) - T0 if args.anchor_file else -np.inf
i_last = np.where(hi & (t > usb_out))[0]; i_last = next(i for i in i_last if not hi[i + 1:i + 1 + 20 * k].any())   # wires removed: board off for 10 s after
t_off = t[i_last]
pa, pb = (float(x) for x in args.pi_window.split(',')) if args.pi_window else (t_off + 2, t[-1])
pi_base = win_mean(pa, pb); pi_sd30 = np.std([win_mean(a, a + 30) for a in np.arange(pa, pb - 29, 1.0)]) if pb - pa >= 31 else np.nan

if args.anchor_file:
    af = dict(re.findall(r'(\w+)=(\S+)', open(args.anchor_file).read())); c0 = float(af['board_zero_epoch']) - T0; usb_out = float(af['usb_out_epoch']) - T0
    print('anchor file: board time 0 at %.2f s before the trace; USB pulled at %.1f s' % (-c0, usb_out))
    ds = np.arange(c0 - args.offset_search, c0 + args.offset_search, 0.01); t_on = np.nan
elif args.anchor_trace:
    # round-r phase start = A0 + A1*r + rel[phase] (board seconds); fit the wall-clock time E of board time 0 on round 0 in the anchor trace
    f = tl[tl.phase == tl.phase.iloc[0]].groupby('round').start_ms.first() / 1e3; A1, A0 = np.polyfit(f.index, f.values, 1)
    rel = (tl.start_ms / 1e3 - (A0 + A1 * tl['round'])).groupby(tl.phase, sort=False).mean(); dur = tl.groupby('phase', sort=False).dur_ms.mean() / 1e3
    an = pd.read_csv(args.anchor_trace); TA = an.t.values; sig = binned(TA, an.ma.values); x0 = TA[-1] - args.anchor_secs
    sig = sig[int((x0 - TA[0]) * 100):]
    Es = np.arange(TA[-1] - 2 * args.anchor_secs, TA[-1] - 5, 0.01)
    sc = [corr(sig, [(A0 + rel[ph] + E - x0, A0 + rel[ph] + dur[ph] + E - x0) for ph in rel.index]) for E in Es]
    E = Es[int(np.argmax(sc))]; c0 = E - T0
    print('anchor: board time 0 at %.2f s before the trace (fit %.3f); round period %.3f s' % (-c0, max(sc), A1))
    ds = np.arange(c0 - 1, c0 + 1, 0.01)
    t_on = np.nan
else:
    base0 = np.median(ma[t < 20]); hi0 = rm > base0 + 15
    t_on = next(t[i] for i in range(len(t)) if hi0[i] and hi0[i:i + 4 * k].all())
    ds = t_on + np.arange(-1.0, 3.0, 0.01)

# fine offset: phase starts on the trace at c + start_ms/1000; maximize the template correlation over the stretch the board was on
sig = binned(t, ma); lo = 0 if np.isnan(t_on) else t_on
on_wins = lambda c: [(c + r.start_ms / 1e3 - lo, c + (r.start_ms + r.dur_ms) / 1e3 - lo) for r in tl.itertuples()]
lo = max(lo, usb_out + 1)
sig_on = sig[int(lo * 100):int(t_off * 100)]
sc = [corr(sig_on, on_wins(c)) for c in ds]; c = ds[int(np.argmax(sc))]

rows = []
for r in tl.itertuples():
    a = c + r.start_ms / 1e3; b = a + r.dur_ms / 1e3
    if a - 4 < max(t[0], 0 if np.isnan(t_on) else t_on, usb_out) + 0.5 or b + 4 > t_off - 0.5: continue    # whole phase and both gaps on the trace, USB out
    i_ph = win_mean(a + 1.0, b - 0.5)
    i_idle = np.nanmean([win_mean(a - 4.0 + 0.5, a - 0.3), win_mean(b + 0.5, b + 3.7)])     # the idle gaps before and after
    rows.append(dict(round=r.round, phase=r.phase, iters=r.iters, per_us=r.per_us, ok=r.ok, board_ma=i_ph - pi_base, idle_ma=i_idle - pi_base,
                     extra_ma=i_ph - i_idle, mj_per_iter=V * (i_ph - pi_base) * r.per_us / 1e6, extra_mj_per_iter=V * (i_ph - i_idle) * r.per_us / 1e6))
df = pd.DataFrame(rows)
g = df.groupby('phase', sort=False).agg(rounds=('round', 'count'), per_ms=('per_us', lambda x: x.mean() / 1e3), board_ma=('board_ma', 'mean'),
                                         board_ma_sd=('board_ma', 'std'), idle_ma=('idle_ma', 'mean'), extra_ma=('extra_ma', 'mean'),
                                         extra_ma_sd=('extra_ma', 'std'), mj=('mj_per_iter', 'mean'), mj_sd=('mj_per_iter', 'std'),
                                         extra_mj=('extra_mj_per_iter', 'mean'), ok=('ok', 'min'))
print('rail %.3f V; Pi alone %.1f mA (%.0f-%.0f s; sd of 30 s means %.1f mA); wires off at %.1f s; offset %.2f s (fit %.3f)'
      % (V, pi_base, pa, pb, pi_sd30, t_off, c, max(sc)))
print(g.round(3).to_string())
pairs = [('fir_acc', 'fir_cpu2'), ('fir_acc', 'fir_cpu1'), ('tc8_acc_cpu1', 'tc8_cpu1'), ('tc8_acc_all', 'tc8_cpu1')]
pairs += [(ph, ph[:-len('_acc_cpu2')] + '_cpu2') for ph in g.index if ph.endswith('_acc_cpu2')]
print('\nenergy per clip / inference, ratio (accelerator setup / CPU setup), whole board and extra over idle:')
for a, b in pairs:
    if a in g.index and b in g.index:
        print('  %-13s / %-9s  board %5.3f   extra %5.3f   time %5.3f' % (a, b, g.mj[a] / g.mj[b], g.extra_mj[a] / g.extra_mj[b], g.per_ms[a] / g.per_ms[b]))
acc = [a for a, b in pairs if a.endswith('_acc_cpu2') and b in g.index]
if len(acc) > 1:   # one inference of each model
    ea, ec = g.mj[acc].sum(), g.mj[[a[:-len('_acc_cpu2')] + '_cpu2' for a in acc]].sum()
    ta, tc = g.per_ms[acc].sum(), g.per_ms[[a[:-len('_acc_cpu2')] + '_cpu2' for a in acc]].sum()
    print('\nall %d models, one inference each: filter on accelerator + 2 cores %.1f mJ (%.2f s), CPU 2 cores %.1f mJ (%.2f s): energy %.3f, time %.3f'
          % (len(acc), ea, ta / 1e3, ec, tc / 1e3, ea / ec, ta / tc))
if any(ph.endswith('_rsa') for ph in g.index):    # schedule 2: original networks, four setups
    keys = [ph[:-4] for ph in g.index if ph.endswith('_rsa')]; S = ['cpu1', 'cpu2', 'hyb', 'rsa']
    tab = pd.DataFrame({st: [g.mj.get(k + '_' + st, np.nan) for k in keys] for st in S}, index=keys)
    tab['hyb/cpu1'] = tab.hyb / tab.cpu1; tab['hyb/cpu2'] = tab.hyb / tab.cpu2; tab['rsa/cpu1'] = tab.rsa / tab.cpu1
    print('\noriginal networks, mJ per inference (cpu1 one core, cpu2 two cores, hyb accelerator + CPU, rsa accelerator path):')
    print(tab.round(3).to_string())
    tot = tab[S].sum(); tt = pd.Series({st: sum(g.per_ms.get(k + '_' + st, np.nan) for k in keys) for st in S})
    print('all %d: ' % len(keys) + '  '.join('%s %.0f mJ (%.2f s)' % (st, tot[st], tt[st] / 1e3) for st in S)
          + '   hyb/cpu1 %.3f  hyb/cpu2 %.3f  rsa/cpu1 %.3f' % (tot.hyb / tot.cpu1, tot.hyb / tot.cpu2, tot.rsa / tot.cpu1))
os.makedirs(os.path.dirname(args.out), exist_ok=True); g.to_csv(args.out); df.to_csv(args.out.replace('.csv', '_rounds.csv'), index=False)
