"""Reconstruct region proposals from the frozen TRAIN explanation inputs."""
import numpy as np
from .io import read
from .regions import channel_subset, narrow_regions, coverage_regions


def frequency_profile(positive_class_channel):
    p = np.asarray(positive_class_channel, dtype=float)
    if p.ndim != 3 or len(p) < 2 or np.any(p < 0) or not np.isfinite(p).all():
        raise ValueError('Expected nonnegative [class, channel, frequency] input')
    mass = p.sum(-1, keepdims=True)
    p = np.divide(p, mass, out=np.zeros_like(p), where=mass > 0)
    excess = np.maximum((len(p)*p-p.sum(0, keepdims=True))/(len(p)-1), 0)
    if excess.max() <= 1e-14:
        raise ValueError('No class-specific frequency guidance')
    profile = excess.mean(1).max(0)
    return profile/profile.sum()


def verify_proposals(root, dataset, rows):
    directory = root / 'construction/guidance' / dataset
    checks = []
    for seed in (1732, 1733, 1734):
        source = directory / str(seed)
        with np.load(source/'profile_details.npz', allow_pickle=False) as details:
            reconstructed = frequency_profile(details['IG_positive_pcc'])
            mass = details['IG_absolute_class_sensor_mass']
            channels = (mass/mass.sum(1, keepdims=True)).mean(0)
        with np.load(source/'profiles.npz', allow_pickle=False) as frozen:
            np.testing.assert_allclose(reconstructed, frozen['IG'], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(channels, read(source/'channels.json')['IG'], rtol=1e-10, atol=1e-12)
    for row in rows:
        seed = row.get('seed')
        if seed not in (1732, 1733, 1734) or not row.get('neural_dependency', row.get('effective_guidance', False)):
            continue
        source = directory / str(seed)
        with np.load(source/'profiles.npz', allow_pickle=False) as z:
            profile = z['IG']
        ranking = read(source/'channels.json')['IG']
        geometry = row['channel_intervals']
        active = [j for j, bounds in enumerate(geometry) if bounds]
        template = row.get('template', '')
        mode = row.get('mode', '')
        if template in ('C1', 'C2') or mode == 'sensor_subset':
            expected = channel_subset(ranking, len(active))
            ok = expected == active
        elif template in ('L2', 'L4') or mode == 'narrow_positive':
            expected = narrow_regions(profile, len(geometry[active[0]]))
            ok = all(geometry[j] == expected for j in active)
        elif mode == 'full_coverage':
            expected = coverage_regions(profile, len(geometry[active[0]]))
            ok = all(geometry[j] == expected for j in active)
        else:
            continue
        checks.append(dict(candidate=row['id'], matches=ok))
    if any(not c['matches'] for c in checks):
        raise ValueError(f'Frozen guidance proposal mismatch: {[c for c in checks if not c["matches"]]}')
    return checks
