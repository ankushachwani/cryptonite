"""Raw-audio input for the long-filter model: 16000 samples -> 4-bit unsigned (0..15), one byte each.
The host peak-normalizes each clip first (like the host-side MFCC for the other models) so the 16 levels are used well."""
import numpy as np

L = 16000


def to_q4(w_i16):
    """int16 clip(s) (..., <=16000) -> uint8 0..15 (..., 16000). Silence stays near the middle level because of the peak floor."""
    x = np.asarray(w_i16, np.float64) / 32768.0
    if x.shape[-1] < L: x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, L - x.shape[-1])])
    x = x[..., :L]
    peak = np.abs(x).max(axis=-1, keepdims=True)
    x = x / np.maximum(peak, 0.02)
    return np.clip(np.floor((x + 1.0) * 7.5 + 0.5), 0, 15).astype(np.uint8)
