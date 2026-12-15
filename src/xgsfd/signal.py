"""The frozen native one-second STFT/PSD contract."""
import numpy as np
from scipy.signal.windows import hann
from numpy.lib.stride_tricks import sliding_window_view


def native_psd(samples, settings):
    fs = settings['fs_hz']
    x = np.asarray(samples, dtype=np.float64)
    if x.shape != (fs,) or not np.isfinite(x).all():
        raise ValueError('Expected one finite second at the native sampling rate')
    length, hop = fs // 2, fs // 8
    window = hann(length, sym=False)
    frames = sliding_window_view(x - x.mean(), length)[::hop]
    transform = np.fft.rfft(frames * window, n=length, axis=-1)
    power = np.abs(transform) ** 2 / (fs * np.sum(window * window))
    power[:, 1:-1] *= 2
    frequency = np.fft.rfftfreq(length, 1 / fs)
    keep = (frequency >= settings['min_hz']) & (frequency <= settings['max_hz'])
    result = power[:, keep].T.astype(np.float32)
    if result.shape != (settings['frequency_bins'], 5) or not np.isfinite(result).all():
        raise ValueError('PSD disagrees with frozen support')
    return result
