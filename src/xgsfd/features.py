"""Exactly two retained feature families: spectral5 and micro5."""
import numpy as np


def mean_features(q, intervals, family):
    q = np.asarray(q, dtype=np.float64)
    if q.ndim == 1:
        q = q[None]
    bounds = np.asarray(intervals, dtype=int)
    if (q.ndim != 2 or not np.isfinite(q).all() or np.any(q < 0)
            or bounds.ndim != 2 or bounds.shape[1] != 2):
        raise ValueError('Expected finite nonnegative mean PSD and interval pairs')
    a, b = bounds.T
    minimum = 5 if family == 'micro5' else 2
    if np.any(a < 0) or np.any(b > q.shape[1]) or np.any(b-a < minimum):
        raise ValueError('Invalid half-open intervals')

    def sums(values):
        cumulative = np.pad(np.cumsum(values, axis=1), ((0, 0), (1, 0)))
        return cumulative[:, b] - cumulative[:, a]

    if family == 'micro5':
        edges = np.array([np.linspace(lo, hi, 6, dtype=int) for lo, hi in bounds])
        cumulative = np.pad(np.cumsum(q, axis=1), ((0, 0), (1, 0)))
        power = np.maximum(2 * (cumulative[:, edges[:, 1:]] - cumulative[:, edges[:, :-1]]), 0)
        return (10 * np.log10(np.maximum(power, 1e-30))).astype(np.float32)
    if family != 'spectral5':
        raise ValueError('Unknown feature family')
    total = np.maximum(sums(q), 0)
    den = np.maximum(total, 1e-30)
    frequency = (2 + 2 * np.arange(q.shape[1]))[None]
    level = 10 * np.log10(np.maximum(2 * total, 1e-30))
    relative = total / np.maximum(q.sum(1)[:, None], 1e-30)
    center = sums(q * frequency) / den
    spread = np.sqrt(np.maximum(sums(q * frequency * frequency) / den - center * center, 0))
    entropy = (np.log(den) - sums(q * np.log(np.maximum(q, 1e-30))) / den) / np.log(b-a)[None]
    return np.stack([level, relative, center, spread, np.clip(entropy, 0, 1)], -1).astype(np.float32)


def measurements(psd_by_channel, geometry, family):
    blocks = []
    for channel, bounds in enumerate(geometry):
        if bounds:
            p = np.asarray(psd_by_channel[channel])
            if p.ndim != 2 or p.shape[-1] != 5:
                raise ValueError('Expected [frequency, five frames] PSD')
            blocks.append(mean_features(p.astype(np.float64).mean(-1), bounds, family).reshape(-1))
    if not blocks:
        raise ValueError('No active channels')
    return np.concatenate(blocks).astype(np.float64)


def variable_dictionary(geometry, family, channels):
    names = ['level_db', 'relative_power', 'centroid_hz', 'spread_hz', 'normalized_entropy']
    units = ['numeric integrated power, dB', 'fraction', 'Hz', 'Hz', 'dimensionless']
    rows = []
    for channel, bounds in enumerate(geometry):
        for region, (a, b) in enumerate(bounds):
            edges = np.linspace(a, b, 6, dtype=int)
            for j in range(5):
                lo, hi = (a, b) if family == 'spectral5' else (int(edges[j]), int(edges[j+1]))
                rows.append(dict(index=len(rows), channel_index=channel, channel_name=channels[channel],
                                 region=region, mother_bins=[a, b], bins=[lo, hi],
                                 centers_Hz=[2+2*lo, 2+2*(hi-1)],
                                 descriptor=names[j] if family == 'spectral5' else 'micro_log_power',
                                 units=units[j] if family == 'spectral5' else units[0],
                                 global_context=family == 'spectral5' and j == 1))
    return rows
