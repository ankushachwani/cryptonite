#!/usr/bin/env python3
"""Live presentation demo: runs the same models on the ESP32 five ways and draws the times as they come in.

    python3 demo.py            connect to Tailscale, run on the board through the Pi, draw the graph live
    python3 demo.py --saved    no board or network needed: redraw the last complete run, labeled as a replay with its date
    python3 demo.py --flash    build and flash the firmware from this repo (about 2 minutes, do this before presenting)

Press f in the window for full screen. Every run is timed on the board and checked against the numpy simulation.
The script sends everything the Pi needs over ssh, so the only thing it needs there is the flashed firmware.
The graph is also saved to results/figures/demo.png.
"""
import argparse, base64, csv, json, os, queue, shlex, shutil, subprocess, sys, threading, time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PI, LOCK = 'ankushachwani@100.87.8.122', '/usr/local/share/esp32.lock'      # the Pi's Tailscale address
PIO = '~/.platformio/penv/bin/pio'
RAW, TAB, ART = (os.path.join(ROOT, *p) for p in (('results', 'raw'), ('results', 'tables'), ('benchmark', 'export', 'artifacts')))
SAVED, FIGURE = os.path.join(RAW, 'demo_last_run.json'), os.path.join(ROOT, 'results', 'figures', 'demo.png')
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=accept-new', PI]

# The best of the ten for hybrid vs CPU and for RSA vs CPU. The ten-model hybrid gain is 1.20x, this one's is 1.47x.
MODELS = ['tc14_15']
NAMES = {'tc14_15': 'TC-ResNet14-1.5'}
DETAILS = '301,392 parameters  ·  conv mostly 1×9, 24–72 channels'   # 12 of its 16 conv layers are 1×9
FRONTEND = {'dnn_l': 'hello', 's': 'hello', 'm': 'hello', 'l': 'hello'}     # everything else: tang
# (label, firmware kernel, RSA_OPT mask, color). Same colors as all_results.png.
SETUPS = [('RSA, unoptimized', 2, 0, '#86b6ef'),
          ('RSA, optimized', 2, 24, '#1c5cab'),
          ('CPU, 1 core', 1, 24, '#52514e'),
          ('Hybrid', 3, 24, '#eb6834'),
          ('CPU, 2 cores', 4, 24, '#1baf7a')]
BASELINE = 2                                                                # CPU, 1 core
SURF, INK, INK2, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#c3c2b7'

# Runs on the Pi after benchmark/host/board.py. Reads one job from stdin, prints one JSON line per result.
AGENT = r'''
import json
def emit(**e): print(json.dumps(e), flush=True)
def until_ready(bd):
    while True:
        ln = bd.readline(timeout=300)
        if ln.startswith('ERR'): raise RuntimeError(ln)
        if ln.startswith('READY'): return
def set_split(bd, split):
    bd.send('SPLIT_RESET'); bd.lines_until('OK', 5)
    for op, nr in split.items():
        bd.send('SPLIT %s %d' % (op, nr)); bd.lines_until('OK', 5)
try:
    job = json.load(sys.stdin)
    bd = Board(); info = bd.info()
    idx = {kv(l)['key']: int(l.split()[1]) for l in info if l.startswith('MODEL')}
    emit(ev='board', chip=kv(info[0])['model'], mhz=kv(info[0])['cpu_mhz'])
    for s, (kernel, mask) in enumerate(job['setups']):
        bd.send('RSA_OPT %d' % mask); bd.lines_until('END', 10)
        for m in job['models']:
            key, frame = m['key'], bytes.fromhex(m['frame']); split = m['split'].get(str(kernel), {})
            emit(ev='start', setup=s, model=key)
            set_split(bd, split)
            bd.send('BENCH %d %d 1 0' % (idx[key], kernel)); until_ready(bd); bd.frame(frame)
            b = kv(bd.lines_until('END', 900)[0])
            set_split(bd, split)                                        # same split again for the bit-exact check
            bd.send('RUN %d %d 1' % (idx[key], kernel)); until_ready(bd); bd.frame(frame)
            while True:
                ln = bd.readline(timeout=900)
                if ln.startswith('R 0 BAD'): bd.frame(frame); continue
                if ln.startswith('R '): break
            bd.lines_until('END', 30)
            emit(ev='result', setup=s, model=key, ms=b['mean_us'] / 1e3, acc=[int(v) for v in ln.split()[4:]])
    emit(ev='done')
except Exception as e:
    emit(ev='error', msg='%s: %s' % (type(e).__name__, e))
'''


def connect():
    """Brings Tailscale up if it's down, then waits until the Pi answers over ssh."""
    ts = shutil.which('tailscale') or '/Applications/Tailscale.app/Contents/MacOS/Tailscale'
    if not os.path.exists(ts): sys.exit('Tailscale is not installed on this machine')

    def state():
        r = subprocess.run([ts, 'status', '--json'], capture_output=True, text=True)
        try: return json.loads(r.stdout)['BackendState']
        except (ValueError, KeyError): return 'NotRunning'

    if state() != 'Running':
        print('Starting Tailscale...', flush=True)
        if state() == 'NotRunning' and sys.platform == 'darwin':      # the app hosts the daemon on a Mac
            subprocess.run(['open', '-ga', 'Tailscale']); time.sleep(3)
        try: subprocess.run([ts, 'up'], timeout=60)                   # no flags: any flag makes it refuse unless all saved settings are repeated
        except subprocess.TimeoutExpired: pass
        if state() != 'Running':
            sys.exit('could not connect to Tailscale. Open the Tailscale app and sign in, or use: python3 demo.py --saved')
    print('Tailscale is up, reaching the Pi at %s...' % PI.split('@')[1], flush=True)
    for _ in range(4):
        r = subprocess.run(SSH + ['true'], capture_output=True, text=True)
        if r.returncode == 0: return
        time.sleep(2)
    sys.exit('Tailscale is up but the Pi did not answer: %s\nCheck that the Pi is on, or use: python3 demo.py --saved' % r.stderr.strip())


def hybrid_splits():
    """model -> kernel -> op -> channels, from the last round of the full two-core benchmark (kernel 3 hybrid, kernel 4 two CPU cores)."""
    last, out = {}, defaultdict(lambda: defaultdict(dict))
    rows = [r for r in csv.DictReader(open(os.path.join(RAW, 'hybrid_layers.csv'))) if r['hyb'] == '1']
    for r in rows:
        k = r['model'], r['kernel']; last[k] = max(last.get(k, ''), r['round'])
    for r in rows:
        if r['round'] == last[r['model'], r['kernel']]: out[r['model']][r['kernel']][r['op']] = int(float(r['nr']))
    return out


def build_job(models):
    feats = {k: np.load(os.path.join(ROOT, 'inputs', 'features_board_%s.npz' % k)) for k in ('hello', 'tang')}
    splits, job, refs = hybrid_splits(), [], {}
    clip = int(feats['hello']['id'][0])
    for key in models:
        s_in = json.load(open(os.path.join(ART, key + '.json')))['s_in']
        x = feats[FRONTEND.get(key, 'tang')]['x'][0]
        frame = np.clip(np.round(x / s_in), -127, 127).astype(np.int8).tobytes()
        job.append(dict(key=key, frame=frame.hex(), split=splits[key]))
        refs[key] = np.load(os.path.join(ART, key + '_sim.npz'))['acc'][clip]
    return dict(models=job, setups=[[k, m] for _, k, m, _ in SETUPS]), refs


def start_board_run(job, events):
    src = open(os.path.join(ROOT, 'benchmark', 'host', 'board.py')).read() + AGENT
    py = "python3 -u -c 'import sys,base64; exec(base64.b64decode(sys.argv[1]))' " + base64.b64encode(src.encode()).decode()
    busy = '{"ev":"error","msg":"another run is holding the board lock"}'
    remote = 'flock -n -E 75 %s %s; [ $? -ne 75 ] || echo %s' % (LOCK, py, shlex.quote(busy))
    proc = subprocess.Popen(SSH + [remote], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def pump():
        proc.stdin.write(json.dumps(job)); proc.stdin.close()
        for line in proc.stdout:
            try: events.put(json.loads(line))
            except ValueError: pass
        code, err = proc.wait(), proc.stderr.read().strip()
        events.put(dict(ev='error', msg=err or 'ssh exited with code %d' % code) if code else dict(ev='closed'))
    threading.Thread(target=pump, daemon=True).start()
    return proc


class Graph:
    def __init__(self, models, subtitle, xmax):
        import matplotlib.pyplot as plt
        from matplotlib.patches import PathPatch
        from matplotlib.path import Path
        self.plt, self.PathPatch, self.Path = plt, PathPatch, Path
        self.models, self.xmax, self.artists = models, xmax, []
        plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'text.color': INK, 'axes.edgecolor': AXIS, 'xtick.color': INK2,
                             'ytick.color': INK, 'axes.facecolor': SURF, 'figure.facecolor': SURF, 'toolbar': 'None'})
        self.fig = plt.figure(figsize=(13.33, 7.5), dpi=100, num='Cryptonite demo')
        self.ax = self.fig.add_axes([0.19, 0.09, 0.76, 0.72])
        self.fig.text(0.03, 0.92, '%s: time for one inference' % NAMES[models[0]], fontsize=24, fontweight='bold', va='center')
        self.sub = self.fig.text(0.03, 0.85, subtitle, fontsize=16, color=INK2, va='center')
        self.status = self.fig.text(0.03, 0.04, '', fontsize=16, color=INK2, va='center')
        ax = self.ax
        ax.set_xlim(0, xmax); ax.set_ylim(len(SETUPS) - 0.5, -0.5); ax.set_axisbelow(True)
        ax.set_yticks(range(len(SETUPS))); ax.set_yticklabels([s[0] for s in SETUPS], fontsize=18)
        ax.set_xticks([])
        ax.tick_params(axis='y', length=0, pad=10)
        for s in ('top', 'right', 'bottom'): ax.spines[s].set_visible(False)

    def bar(self, y, value, color, h=0.42, r_px=6):
        """Square at the baseline, rounded at the data end."""
        box = self.ax.get_window_extent()
        rx = min(r_px * self.xmax / box.width, value)
        ry = r_px * len(SETUPS) / box.height
        y0, y1 = y - h / 2, y + h / 2
        P = self.Path
        verts = [(0, y0), (value - rx, y0), (value, y0), (value, y0 + ry), (value, y1 - ry), (value, y1), (value - rx, y1), (0, y1), (0, y0)]
        codes = [P.MOVETO, P.LINETO, P.CURVE3, P.CURVE3, P.LINETO, P.CURVE3, P.CURVE3, P.LINETO, P.CLOSEPOLY]
        return self.ax.add_patch(self.PathPatch(P(verts, codes), facecolor=color, edgecolor='none'))

    def draw(self, totals, done):
        """totals[setup] = seconds so far, done[setup] = models finished."""
        for a in self.artists: a.remove()
        self.artists = []
        for i, (_, _, _, color) in enumerate(SETUPS):
            if not done[i]: continue
            self.artists.append(self.bar(i, totals[i], color))
            label = '%.2f s' % totals[i]
            if done[BASELINE]:                                          # every comparison is against CPU, 1 core
                ratio = totals[BASELINE] / totals[i]
                label += '   baseline' if i == BASELINE else '   %.2fx %s' % (max(ratio, 1 / ratio), 'faster' if ratio >= 1 else 'slower')
            self.artists.append(self.ax.text(totals[i] + self.xmax * 0.012, i, label, va='center', fontsize=20, fontweight='bold'))
        self.fig.canvas.draw_idle()


def checks_line(results, refs):
    ok = sum(int(np.array_equal(r['acc'], refs[r['model']])) for r in results)
    return '%d of %d runs match the numpy reference bit for bit' % (ok, len(results))


def tally(results):
    totals, done = defaultdict(float), defaultdict(int)
    for r in results:
        totals[r['setup']] += r['ms'] / 1e3; done[r['setup']] += 1
    return totals, done


def save_figure(fig):
    os.makedirs(os.path.dirname(FIGURE), exist_ok=True); fig.savefig(FIGURE, dpi=200)
    print('saved', os.path.relpath(FIGURE, ROOT))


def replay(args):
    if not os.path.exists(SAVED): sys.exit('no saved run yet: run python3 demo.py once with the board connected')
    run = json.load(open(SAVED)); results = run['results']; totals, done = tally(results)
    g = Graph(run['models'], DETAILS + '  ·  replay from %s, not live' % run['when'], totals[0] * 1.5)
    g.draw(totals, done)
    for i, s in enumerate(SETUPS): print('%-18s %8.2f s' % (s[0], totals[i]))
    g.plt.show()


def live(args):
    connect()
    job, refs = build_job(MODELS)
    # bars grow on a fixed axis, scaled from the full benchmark
    expected = {r['model']: float(r['ms_mask0']) / 1e3 for r in csv.DictReader(open(os.path.join(TAB, 'rsa_opt_models.csv')))}
    events = queue.Queue(); proc = start_board_run(job, events)
    g = Graph(MODELS, DETAILS, sum(expected[m] for m in MODELS) * 1.5)
    g.status.set_text('Connecting to the board...')
    g.fig.canvas.manager.show()
    results, chip, mhz, t0, finished = [], '', 0, time.time(), False
    try:
        while g.plt.fignum_exists(g.fig.number):
            while not events.empty():
                e = events.get()
                if e['ev'] == 'board':
                    chip, mhz = e['chip'], e['mhz']
                elif e['ev'] == 'start':
                    g.status.set_text('Running: %s' % SETUPS[e['setup']][0]); g.fig.canvas.draw_idle()
                elif e['ev'] == 'result':
                    results.append(e); g.draw(*tally(results))
                    match = np.array_equal(e['acc'], refs[e['model']])
                    print('%-18s %-8s %10.1f ms  %s' % (SETUPS[e['setup']][0], e['model'], e['ms'], 'bit-exact' if match else 'MISMATCH'), flush=True)
                elif e['ev'] == 'done':
                    finished = True; line = checks_line(results, refs); g.status.set_text(''); g.draw(*tally(results))
                    totals = tally(results)[0]
                    when = time.strftime('%Y-%m-%d %H:%M')
                    with open(SAVED, 'w') as fh: json.dump(dict(when=when, chip=chip, mhz=mhz, models=MODELS, checks=line, results=results), fh)
                    print('\n' + line + ' (took %.0f s)' % (time.time() - t0))
                    for i, s in enumerate(SETUPS): print('%-18s %8.2f s' % (s[0], totals[i]))
                    g.fig.canvas.draw(); save_figure(g.fig)
                elif e['ev'] == 'error':
                    print('error:', e['msg'], file=sys.stderr)
                    print('no live numbers from this run. Redraw the last complete run with: python3 demo.py --saved', file=sys.stderr)
                    g.status.set_text('Board run failed: ' + e['msg'][:90]); g.status.set_color('#c0392b'); g.fig.canvas.draw_idle()
                    if args.exit_when_done: sys.exit(1)
            if finished and args.exit_when_done: break
            g.fig.canvas.start_event_loop(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        if proc.poll() is None: proc.terminate()


def flash(args):
    connect()
    fw =os.path.join(ROOT, 'benchmark', 'firmware') + '/'
    subprocess.run(SSH + ['mkdir -p ~/cryptonite_demo'], check=True)
    subprocess.run(['rsync', '-a', '--delete', '--exclude', '.pio', fw, PI + ':cryptonite_demo/firmware/'], check=True)
    sys.exit(subprocess.run(SSH + ['cd ~/cryptonite_demo/firmware && flock -n %s %s run -t upload --upload-port /dev/ttyUSB0 | tail -3' % (LOCK, PIO)]).returncode)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--saved', action='store_true', help='redraw the last complete run, no board needed')
    ap.add_argument('--flash', action='store_true', help='build and flash the firmware from this repo')
    ap.add_argument('--exit-when-done', action='store_true', help='close the window when the run finishes')
    a = ap.parse_args()
    flash(a) if a.flash else replay(a) if a.saved else live(a)
