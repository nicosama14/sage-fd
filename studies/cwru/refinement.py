"""Bounded representation diagnostics and TRAIN-only teacher consensus.

Every partition in a requested campaign is frozen before its first TEST
evaluation. The classifier is always the existing multinomial logistic model.
"""
from pathlib import Path
from types import SimpleNamespace
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from common import (Corpus, digest, evaluate, fit_grid, log, public, read, save,
                    select, sha256, validate_roles)
import numpy as np
from xgsfd.guidance import frequency_profile
from xgsfd.metrics import score
from xgsfd.model import probabilities
from xgsfd.regions import channel_subset, coverage_regions, narrow_regions


def normalized(values, axis=-1):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Nonnegative finite attribution mass required')
    mass = values.sum(axis=axis, keepdims=True)
    return np.divide(values, mass, out=np.zeros_like(values), where=mass > 0)


def consensus_from_details(positives, absolutes):
    if not positives or len(positives) != len(absolutes):
        raise ValueError('Matching nonempty teacher lists required')
    p = np.stack([normalized(x) for x in positives])
    a = np.stack([normalized(x) for x in absolutes])
    if p.ndim != 4 or a.shape != p.shape[:3]:
        raise ValueError('Expected teacher/class/channel/frequency and teacher/class/channel')
    return frequency_profile(p.mean(0)), a.mean((0, 1))


def compact_select(rows, margin):
    """Fixed engineering tolerance, with the same rule for every selector."""
    if margin < 0:
        raise ValueError('Negative compactness tolerance')
    best = max(r['VAL'] for r in rows)
    eligible = [r for r in rows if r['VAL'] >= best-margin-1e-12]
    return min(eligible, key=lambda r: (r['dimension'], -r['VAL'],
                                      r['VAL_nominal_logloss'], r['C'], r['id'], r['recipe']))


def nominal_select(rows):
    best = max(r['VAL'] for r in rows)
    return min((r for r in rows if r['VAL'] >= best-1e-12),
               key=lambda r: (r['VAL_nominal_logloss'], r['dimension'], r['C'], r['id'], r['recipe']))


def get_source(config, settings, ds, split):
    base = Path(config['output_root']) / settings['source_directory'] / ds / split
    source = read(base / 'selection.json')
    identity = read(base / 'run_identity.json')
    effective = dict(config, source_root=identity['configuration']['source_root'])
    corpus = Corpus(effective, ds)
    roles = source['split']['roles']
    validate_roles(corpus.parents, roles, source['split'].get('excluded_condition'))
    if corpus.signature != identity['source_manifests']:
        raise ValueError('Source acquisition manifests changed')
    return corpus, source, roles


def consensus(corpus, source, roles, seeds):
    positive, absolute, provenance = [], [], []
    train_ids = {r['sample_id'] for r in corpus.samples if roles[r['acquisition_id']] == 'TRAIN'}
    for seed in seeds:
        teacher = source['teachers'][str(seed)]
        directory = Path(teacher['source_directory'])
        identity = read(directory / 'identity.json')
        stamp = read(directory / 'guidance/guidance.json')
        if (identity['roles'] != digest(roles) or identity['source_manifests'] != corpus.signature
                or not stamp['IG_valid'] or not set(stamp['TRAIN_samples']).issubset(train_ids)):
            raise ValueError('Incompatible or non-TRAIN guidance')
        if sha256(directory / 'best.pt') != teacher['checkpoint_sha256']:
            raise ValueError('Teacher checkpoint changed')
        detail_path = directory / 'guidance/IG_details.npz'
        with np.load(detail_path) as details, np.load(directory / 'guidance/profiles.npz') as profiles:
            p, a = details['positive'].copy(), details['absolute'].copy()
            np.testing.assert_allclose(frequency_profile(p), profiles['IG'], rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(normalized(a).mean(0), profiles['IG_channels'], rtol=1e-10, atol=1e-12)
        positive.append(p)
        absolute.append(a)
        provenance.append(dict(seed=seed, directory=str(directory), details_sha256=sha256(detail_path),
                               checkpoint_sha256=teacher['checkpoint_sha256'],
                               correct_class_counts=stamp['correct_class_counts']))
    profile, channels = consensus_from_details(positive, absolute)
    return profile, channels, provenance


def uniform(f, n):
    edges = np.linspace(0, f, n+1, dtype=int)
    return [[int(a), int(b)] for a, b in zip(edges[:-1], edges[1:])]


def feature_values(corpus, roles, spec, source, include_test=False):
    if spec['geometry'] is not None:
        return corpus.features(spec['geometry'], spec['family'], spec['local'])[0]
    if spec['family'] == 'log_mean_psd':
        return (10*np.log10(np.maximum(corpus.mean_psd(), 1e-30))).reshape(1, len(corpus.samples), -1)
    directory = Path(source['input_directory'])
    stamp = read(directory / 'input_identity.json')
    if stamp['roles'] != digest(roles) or stamp['source_manifests'] != corpus.signature:
        raise ValueError('Wrong teacher-input normalization')
    shape = np.load(directory / 'TRAIN.npy', mmap_mode='r').shape[1:]
    flat = spec['family'] == 'teacher_input_flat'
    d = int(np.prod(shape if flat else shape[:-1]))
    result = np.zeros((1, len(corpus.samples), d), dtype=np.float64)
    for role in (['TRAIN', 'VAL', 'TEST'] if include_test else ['TRAIN', 'VAL']):
        a = np.load(directory / (role+'.npy'), mmap_mode='r')
        ids = corpus.indices(roles, role)
        result[0, ids] = np.asarray(a).reshape(len(a), -1) if flat else np.asarray(a).mean(-1).reshape(len(a), -1)
    return result


def evaluate_partition(config, settings, kind, ds, split):
    corpus, source, roles = get_source(config, settings, ds, split)
    out = Path(config['output_root']) / settings['destination_directory'] / kind / ds / split
    selection = read(out / 'selection.json')
    if (out / 'summary.json').exists():
        return read(out / 'summary.json')
    results, evaluated = {}, {}
    for name, row in selection['decisions'].items():
        key = digest(row)[:20]
        if key not in evaluated:
            features = feature_values(corpus, roles, row['spec'], source, include_test=True)
            with np.load(row['fit_path']) as z:
                fitted = dict(row, mean=z['mean'].copy(), std=z['std'].copy(),
                              model=SimpleNamespace(coef_=z['coef'].copy(), intercept_=z['intercept'].copy()))
            val = corpus.indices(roles, 'VAL')
            p = probabilities(((features[:, val]-fitted['mean'])/fitted['std']) @ fitted['model'].coef_.T
                              + fitted['model'].intercept_)
            np.testing.assert_allclose(score(corpus.labels[val], p[0])['macro_f1'], row['VAL'], atol=1e-12, rtol=0)
            result = evaluate(corpus, roles, fitted, features, out / 'evaluations' / key)
            with np.load(result['equation_file']) as equation:
                replay = probabilities(features[0, val] @ equation['beta'].T + equation['intercept'])
            np.testing.assert_allclose(replay, p[0], atol=1e-10, rtol=1e-8)
            evaluated[key] = result
            corpus._features.clear()
            log(phase='refinement_TEST', kind=kind, dataset=ds, split=split, id=row['id'],
                recipe=row['recipe'], TEST=result['TEST'], dimension=row['dimension'])
            del features
        results[name] = evaluated[key]
    summary = dict(status='COMPLETE', kind=kind, dataset=ds, split=split, results=results,
                   source_signature=corpus.signature, status_scope='development, same observed acquisition population')
    save(out / 'summary.json', summary)
    return summary
