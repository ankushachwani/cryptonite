"""Build the benchmark input set from the official Speech Commands v0.02 *test* tarball (clips never used in training).

  python benchmark/inputs_tools/build_inputs.py --src .cache/test_set

Outputs (all deterministic, seed 0):
  inputs/manifest.csv            every one of the 4890 clips: class, speaker, loudness / brightness / activity stats,
                                 role (calib | eval) and whether it is in the diverse on-board subset
  inputs/board_subset/<class>/*.wav   the diverse subset that is streamed to the ESP32 (N_PER_CLASS per class)
  inputs/features_board_{hello,tang}.npz   its normalized fp32 MFCC features (model input before int8 quantization)
  .cache/feats_{hello,tang}.npy, .cache/waves.npy   full-set caches (not committed)

Roles: 'calib' (100 clips/class) is only used to choose int8 activation scales; 'eval' (the rest) is used for every
accuracy number. The board subset is drawn from 'eval' with farthest-point sampling over loudness, spectral centroid,
zero-crossing rate and active duration, at most one clip per speaker, so it spans quiet/loud, dark/bright, short/long.
"""
import argparse, csv, os, sys, shutil
import numpy as np
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmark'))
from common.zoo import CLASSES, FOLDER_TO_CLASS
from common.frontend import features

p = argparse.ArgumentParser()
p.add_argument('--src', default=os.path.join(ROOT, '.cache', 'test_set'))
p.add_argument('--n_per_class', type=int, default=20)
p.add_argument('--calib_per_class', type=int, default=100)
args = p.parse_args()
CACHE = os.path.join(ROOT, '.cache'); INP = os.path.join(ROOT, 'inputs')
os.makedirs(INP, exist_ok=True)

# ---- index + load -----------------------------------------------------------------------------
rows = []
for folder in sorted(FOLDER_TO_CLASS):
    for f in sorted(os.listdir(os.path.join(args.src, folder))):
        if f.endswith('.wav'): rows.append((folder, f))
waves = np.zeros((len(rows), 16000), np.int16)
for i, (fo, f) in enumerate(rows):
    _, d = wavfile.read(os.path.join(args.src, fo, f)); waves[i, :min(16000, len(d))] = d[:16000]
y = np.array([FOLDER_TO_CLASS[fo] for fo, _ in rows])
spk = np.array([f.split('_')[0] for _, f in rows])
np.save(os.path.join(CACHE, 'waves.npy'), waves)
print('clips', len(rows), 'classes', np.bincount(y))

# ---- per-clip descriptors ----------------------------------------------------------------------
w = waves.astype(np.float64) / 32768.0
rms = np.sqrt((w ** 2).mean(1) + 1e-12); rms_db = 20 * np.log10(rms)
fr = w[:, :16000 // 160 * 160].reshape(len(w), -1, 160); fe = 10 * np.log10((fr ** 2).mean(2) + 1e-12)
active = (fe > fe.max(1, keepdims=True) - 30).mean(1)                                # fraction of 10 ms frames within 30 dB of the peak frame
spec = np.abs(np.fft.rfft(w * np.hanning(16000), axis=1)); fr_hz = np.fft.rfftfreq(16000, 1 / 16000)
centroid = (spec * fr_hz).sum(1) / (spec.sum(1) + 1e-9)
zcr = (np.diff(np.sign(w), axis=1) != 0).mean(1)

# ---- roles + diverse subset --------------------------------------------------------------------
rng = np.random.RandomState(0)
role = np.array(['eval'] * len(y), dtype=object); board = np.zeros(len(y), bool)
D = np.stack([rms_db, centroid, zcr, active], 1); D = (D - D.mean(0)) / D.std(0)
for c in range(len(CLASSES)):
    idx = np.where(y == c)[0]
    cal = rng.choice(idx, args.calib_per_class, replace=False); role[cal] = 'calib'
    pool = np.array([i for i in idx if role[i] == 'eval'])
    med = np.median(D[pool], 0); first = pool[np.argmin(((D[pool] - med) ** 2).sum(1))]
    chosen = [first]; used = {spk[first]}
    dmin = ((D[pool] - D[first]) ** 2).sum(1)
    while len(chosen) < args.n_per_class:
        order = np.argsort(-dmin)
        pick = next((pool[j] for j in order if spk[pool[j]] not in used), pool[order[0]])
        chosen.append(pick); used.add(spk[pick])
        dmin = np.minimum(dmin, ((D[pool] - D[pick]) ** 2).sum(1))
    board[chosen] = True
print('calib', (role == 'calib').sum(), 'eval', (role == 'eval').sum(), 'board', board.sum())

# ---- write manifest + board wavs ---------------------------------------------------------------
with open(os.path.join(INP, 'manifest.csv'), 'w', newline='') as fh:
    wr = csv.writer(fh)
    wr.writerow(['id', 'file', 'label', 'class', 'speaker', 'rms_dbfs', 'centroid_hz', 'zcr', 'active_frac', 'role', 'board_subset'])
    for i, (fo, f) in enumerate(rows):
        wr.writerow([i, f'{fo}/{f}', y[i], CLASSES[y[i]], spk[i], round(rms_db[i], 1), round(centroid[i]), round(zcr[i], 3),
                     round(active[i], 2), role[i], int(board[i])])
bd = os.path.join(INP, 'board_subset'); shutil.rmtree(bd, ignore_errors=True)
for i in np.where(board)[0]:
    os.makedirs(os.path.join(bd, CLASSES[y[i]]), exist_ok=True)
    shutil.copy(os.path.join(args.src, rows[i][0], rows[i][1]), os.path.join(bd, CLASSES[y[i]], rows[i][1]))

# ---- features (training-identical MFCC, per clip) -----------------------------------------------
import numpy as np
for kind, ref in (('hello', 's'), ('tang', 'tc8')):
    z = np.load(os.path.join(ROOT, 'cryptonite_kws', 'weights', ref + '.npz'))
    mu, sd = z['mu'].ravel().astype(np.float32), z['sd'].ravel().astype(np.float32)
    F = features(waves, kind, mu, sd); np.save(os.path.join(CACHE, f'feats_{kind}.npy'), F)
    bi = np.where(board)[0]
    np.savez_compressed(os.path.join(INP, f'features_board_{kind}.npz'), x=F[bi], y=y[bi], id=bi)
    print(kind, F.shape, 'mean %.3f std %.3f' % (F.mean(), F.std()))
np.savez(os.path.join(CACHE, 'meta.npz'), y=y, role=role.astype(str), board=board)
