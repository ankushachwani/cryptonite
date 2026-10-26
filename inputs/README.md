# Benchmark inputs

All inputs come from the **official Speech Commands v0.02 test set**
(`speech_commands_test_set_v0.02.tar.gz`, CC BY 4.0): 4,890 one-second clips, 12 classes
(`silence`, `unknown`, `yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`), none of which were used to train the models.

| file | what |
|---|---|
| `manifest.csv` | one row per clip (4,890): label, speaker id, loudness (dBFS), spectral centroid, zero-crossing rate, active-speech fraction, `role`, `board_subset` |
| `board_subset/<class>/*.wav` | the **240 clips (20 per class)** streamed to the ESP32 for every on-board accuracy / bit-exactness / per-clip-latency run |
| `features_board_hello.npz`, `features_board_tang.npz` | those 240 clips as normalised fp32 MFCC features (`x`), labels (`y`) and manifest ids (`id`). `hello` = 49x10 (DNN-L, DS-CNN-S/M/L), `tang` = 101x40 (TC-ResNets, res nets) |

## How the roles are split

* `calib` (100 clips per class = 1,200): only used to choose int8 activation scales (post-training quantisation).
* `eval` (the other 3,690): every accuracy number in `results/` is computed on these. The board subset is drawn from `eval`.

## Why the 240 clips are diverse

Per class, clips are picked by **farthest-point sampling** in the standardised space of
(loudness, spectral centroid, zero-crossing rate, active duration), starting from the class median, with **at most one clip per speaker**.
So the subset spans quiet to loud, dark to bright voices, short to long utterances and many speakers, instead of 20 near-identical clips.
The int8 kernels have no data-dependent control flow beyond clamping, so per-clip latency barely varies; the diversity is there for
accuracy and for catching any numerical difference between the board and the reference (checked bit for bit, see `results/`).

## Rebuild

```
PYTHONPATH=.cache/pylib:benchmark python3 benchmark/inputs_tools/build_inputs.py --src <extracted test set dir>
```

The front end is the exact torchaudio MFCC used in training (`benchmark/common/frontend.py`), applied **per clip**
(torchaudio's 80 dB floor is otherwise taken over a whole batch, which would make a clip's features depend on its neighbours).
