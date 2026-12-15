"""Frozen channel, local-window and full-coverage region proposals."""
import numpy as np


def top_windows(scores, count, width=32):
    selected = []
    for a in np.argsort(-np.asarray(scores), kind='stable'):
        a = int(a)
        if all(a+width <= c or b <= a for c, b in selected):
            selected.append([a, a+width])
            if len(selected) == count:
                return sorted(selected)
    raise ValueError('Insufficient nonoverlapping windows')


def narrow_regions(profile, count, width=32):
    p = np.asarray(profile, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any(p < 0) or p.sum() <= 0:
        raise ValueError('Expected an informative frequency profile')
    return top_windows(np.convolve(p, np.ones(width), mode='valid'), count, width)


def channel_subset(scores, count):
    scores = np.asarray(scores)
    if not 0 < count < len(scores):
        raise ValueError('Only proper channel subsets are admissible')
    return sorted(np.lexsort((np.arange(len(scores)), -scores))[:count].tolist())


def coverage_regions(profile, count, minimum=32):
    p = np.asarray(profile, dtype=float)
    if p.ndim != 1 or np.any(p < 0) or not np.isfinite(p).all() or p.sum() <= 0 or len(p) < count*minimum:
        raise ValueError('Invalid coverage profile or budget')
    cuts = np.searchsorted(np.cumsum(p), np.arange(1, count)*p.sum()/count)+1
    edges = [0]
    for j, cut in enumerate(cuts, 1):
        edges.append(int(np.clip(cut, edges[-1]+minimum, len(p)-(count-j)*minimum)))
    edges.append(len(p))
    return [[a, b] for a, b in zip(edges[:-1], edges[1:])]


def finite_cases(geometry, frequency_bins, local):
    if not local:
        return [dict(name='nominal', channel_intervals=geometry)]
    active = [bounds for bounds in geometry if bounds]
    if not active or any(bounds != active[0] for bounds in active):
        raise ValueError('Local regions must be shared across active channels')
    count = len(active[0])
    shifts = [('nominal', [0]*count)]
    for j in range(count):
        for delta in (-2, -1, 1, 2):
            shift = [0]*count
            shift[j] = delta
            shifts.append((f'region_{j}_{delta:+d}', shift))
    shifts.extend((f'all_{delta:+d}', [delta]*count) for delta in (-2, -1, 1, 2))
    cases = []
    for name, shift in shifts:
        bounds = []
        for (a, b), delta in zip(active[0], shift):
            start = max(0, min(frequency_bins-(b-a), a+delta))
            bounds.append([start, start+b-a])
        cases.append(dict(name=name, channel_intervals=[bounds if old else [] for old in geometry]))
    return cases
