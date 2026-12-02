"""Long 1-D filter on real test clips (run on the host the ESP32 is plugged into, from the repo root, after flashing the firmware):
    python3 benchmark/host/run_fir_clips.py [--clips 240] [--taps 128]
Filter: windowed-sinc band-pass 300-3400 Hz at 16 kHz, taps rounded to 4-bit signed (-7..7). Audio: the 240 board-subset clips of the official test set,
16000 samples each, quantized to 4 bits unsigned (0..15). Every accelerator output is checked on the board against the CPU kernels and here against numpy.
Writes results/raw/fir_clips.csv
"""
import argparse, csv, glob, os, sys, wave
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
from board import Board, kv
p = argparse.ArgumentParser(); p.add_argument('--clips', type=int, default=240); p.add_argument('--taps', type=int, default=128); args = p.parse_args()
K, L = args.taps, 16000

def design(K, fs=16000, lo=300, hi=3400):
    n = np.arange(K) - (K - 1) / 2
    h = (np.sinc(2 * hi / fs * n) * 2 * hi / fs - np.sinc(2 * lo / fs * n) * 2 * lo / fs) * np.hamming(K)
    return np.round(h / np.abs(h).max() * 7).astype(np.int8)
def load(path):
    w = wave.open(path); s = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float64)
    s = np.pad(s, (0, max(0, L - len(s))))[:L]
    return np.clip(np.round((s / 32768.0 + 1.0) * 7.5), 0, 15).astype(np.uint8)
def reference(x, w):
    y = np.correlate(x.astype(np.int64), w.astype(np.int64), mode='valid')           # y[n] = sum_k x[n+k] w[k]
    return int(y.sum()), int((y * (np.arange(len(y)) % 251 + 1)).sum())

w = design(K)
files = sorted(glob.glob(os.path.join(ROOT, 'inputs', 'board_subset', '*', '*.wav')))[::max(1, 240 // args.clips)][:args.clips]
clips = [load(f) for f in files]
bd = Board(); bd.send(f'FIR_CLIPS {K} {len(clips)}')
assert bd.readline(60) == 'READY'
bd.frame(w.tobytes()); rows = []
for i, (f, x) in enumerate(zip(files, clips)):
    bd.frame(x.tobytes())
    ln = bd.readline(60)
    if ln.startswith('ERR'): raise RuntimeError(ln)
    r = kv(ln); rs, rw = reference(x, w)
    r.update(clip=os.path.relpath(f, ROOT), host_ok=int(r['sum'] == rs and r['sumw'] == rw)); rows.append(r)
    if i % 20 == 0: print(i, ln, 'host_ok', r['host_ok'], flush=True)
assert bd.readline(60).startswith('END')
bad = [r for r in rows if not (r['ok'] and r['host_ok'])]
keys = ['clip', 'plain1_us', 'swar1_us', 'swar2_us', 'acc_us', 'ok', 'host_ok', 'sum', 'sumw']
with open(os.path.join(ROOT, 'results', 'raw', 'fir_clips.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore'); wr.writeheader(); wr.writerows(rows)
m = lambda k: np.mean([r[k] for r in rows]) / 1e3
print('%d clips, %d taps: bit-exact on board %d/%d, matches numpy %d/%d' % (len(rows), K, sum(r['ok'] for r in rows), len(rows), sum(r['host_ok'] for r in rows), len(rows)))
print('mean ms per clip: plain 1 core %.2f | packed 1 core %.2f | packed 2 cores %.2f | accelerator %.2f | accelerator vs packed 2 cores %.2fx' % (
    m('plain1_us'), m('swar1_us'), m('swar2_us'), m('acc_us'), m('swar2_us') / m('acc_us')))
sys.exit(1 if bad else 0)
