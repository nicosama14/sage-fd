"""Shared grouped-partition utilities built on the native measurement API."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import os
import time
import warnings

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_name, '4')

import numpy as np
from xgsfd.data import Dataset
from xgsfd.features import mean_features
from xgsfd.io import read, sha256
from xgsfd.metrics import acquisition_weights, score
from xgsfd.model import probabilities
from xgsfd.regions import finite_cases


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def log(**obj):
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def parents(root, dataset):
    path = Path(root) / f'data/prepared/{dataset}/manifests/acquisitions.jsonl'
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def split_rows(rows, seed, folds=3, validation_fraction=.25):
    """Outer class-stratified acquisition folds; inner class-stratified holdout.

    Class-condition cells with one recording cannot populate every role.
    Repeated folds share acquisitions; they are not independent replicates.
    """
    rng = np.random.default_rng(seed)
    by_class = defaultdict(list)
    for row in sorted(rows, key=lambda r: r['acquisition_id']):
        by_class[row['class_id']].append(row['acquisition_id'])
    if min(map(len, by_class.values())) < folds:
        raise ValueError('Not enough acquisitions per class for outer folds')
    assignments = {}
    for label, ids in by_class.items():
        ids = np.array(ids)[rng.permutation(len(ids))]
        assignments[label] = [list(part) for part in np.array_split(ids, folds)]
    result = []
    for fold in range(folds):
        roles = {}
        for label, parts in assignments.items():
            test = parts[fold]
            remaining = [a for i, part in enumerate(parts) if i != fold for a in part]
            remaining = list(np.array(remaining)[rng.permutation(len(remaining))])
            nval = max(1, round(len(remaining) * validation_fraction))
            if nval >= len(remaining):
                raise ValueError('No TRAIN acquisition remains')
            for role, ids in [('TEST', test), ('VAL', remaining[:nval]), ('TRAIN', remaining[nval:])]:
                roles.update({str(a): role for a in ids})
        validate_roles(rows, roles)
        result.append(dict(id=f'repeat{seed}_fold{fold}', seed=seed, fold=fold, roles=roles))
    return result


def validate_roles(rows, roles, excluded_condition=None):
    if set(roles) != {r['acquisition_id'] for r in rows}:
        raise ValueError('Split does not cover the acquisition population')
    labels = {r['class_id'] for r in rows}
    for role in ['TRAIN', 'VAL', 'TEST']:
        if {r['class_id'] for r in rows if roles[r['acquisition_id']] == role} != labels:
            raise ValueError(f'{role} lacks classes')
    if excluded_condition is not None:
        for row in rows:
            if (row['condition'] == excluded_condition) != (roles[row['acquisition_id']] == 'TEST'):
                raise ValueError('Held-out condition entered development or TEST contains another condition')


def condition_split(rows, condition, seed, fraction=.25):
    rng = np.random.default_rng(seed)
    roles = {r['acquisition_id']: 'TEST' for r in rows if r['condition'] == condition}
    by_class = defaultdict(list)
    for row in sorted(rows, key=lambda r: r['acquisition_id']):
        if row['condition'] != condition:
            by_class[row['class_id']].append(row['acquisition_id'])
    for ids in by_class.values():
        ids = list(np.array(ids)[rng.permutation(len(ids))])
        nval = max(1, round(len(ids) * fraction))
        for j, a in enumerate(ids):
            roles[str(a)] = 'VAL' if j < nval else 'TRAIN'
    validate_roles(rows, roles, condition)
    return dict(id=f'condition{condition}', seed=seed, excluded_condition=condition, roles=roles)


class Corpus:
    def __init__(self, config, dataset):
        self.dataset = dataset
        self.source = Path(config['source_root'])
        self.output = Path(config['output_root'])
        self.directory = self.output / 'cache' / dataset
        self.settings = read(self.source / f'data/prepared/{dataset}/settings.json')
        self.parents = parents(self.source, dataset)
        self.samples = []
        for role in ('TRAIN', 'VAL', 'TEST'):
            self.samples.extend(Dataset(self.source, dataset, role).samples)
        self.labels = np.array([r['class_id'] for r in self.samples])
        self.original = {r['acquisition_id']: r['role'] for r in self.samples}
        self.signature = digest({role: sha256(self.source / f'data/prepared/{dataset}/manifests/{role}.jsonl')
                                 for role in ('TRAIN', 'VAL', 'TEST')})
        self.q = None
        self._features = {}

    def mean_psd(self):
        if self.q is not None:
            return self.q
        self.directory.mkdir(parents=True, exist_ok=True)
        identity = dict(manifests=self.signature, dtype='float64', reduction='float64 arithmetic mean over five native frames')
        path = self.directory / 'mean_psd.npy'
        stamp = self.directory / 'mean_psd.json'
        if stamp.exists():
            if read(stamp) != identity:
                raise ValueError('Cache identity mismatch')
        else:
            shape = (len(self.samples), len(self.settings['channels']), self.settings['frequency_bins'])
            temporary = path.with_suffix('.partial.npy')
            q = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float64, shape=shape)
            offset = 0
            began = time.perf_counter()
            for role in ('TRAIN', 'VAL', 'TEST'):
                store = Dataset(self.source, self.dataset, role)
                for i in range(len(store)):
                    for channel, values in store.psd(i).items():
                        q[offset + i, channel] = values.astype(np.float64).mean(-1)
                    if i % 1000 == 0:
                        log(phase='mean_psd', dataset=self.dataset, role=role, observation=i)
                offset += len(store)
                store.acquisition.cache_clear()
            q.flush()
            del q
            temporary.replace(path)
            save(stamp, identity)
            log(phase='mean_psd_complete', dataset=self.dataset, seconds=time.perf_counter() - began)
        self.q = np.load(path, mmap_mode='r')
        return self.q

    def features(self, geometry, family, local=False):
        cases = finite_cases(geometry, self.settings['frequency_bins'], local)
        key = digest(dict(cases=cases, family=family))
        if key in self._features:
            return self._features[key], cases
        bounds = sorted({tuple(b) for case in cases for intervals in case['channel_intervals'] for b in intervals})
        lookup = {b: j for j, b in enumerate(bounds)}
        blocks = {}
        q = self.mean_psd()
        for ch in range(q.shape[1]):
            if not geometry[ch]:
                continue
            channel_key = (ch, family, tuple(bounds))
            if channel_key not in self._features:
                pieces = [mean_features(q[first:first + 128, ch], bounds, family)
                          for first in range(0, len(q), 128)]
                self._features[channel_key] = np.concatenate(pieces)
            blocks[ch] = self._features[channel_key]
        result = np.stack([np.concatenate([blocks[ch][:, [lookup[tuple(b)] for b in intervals]].reshape(len(q), -1)
                                          for ch, intervals in enumerate(case['channel_intervals']) if intervals], 1)
                           for case in cases]).astype(np.float64)
        self._features[key] = result
        return result, cases

    def indices(self, roles, role):
        return np.array([i for i, r in enumerate(self.samples) if roles[r['acquisition_id']] == role], dtype=int)

    def role_samples(self, indices, role):
        return [dict(self.samples[i], role=role) for i in indices]


def balanced_loss(y, p, samples):
    weights = acquisition_weights(samples, require_train=False)
    return float(np.average(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)), weights=weights))


def fit_grid(corpus, roles, features, recipe, cs, identifier):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    train = corpus.indices(roles, 'TRAIN')
    val = corpus.indices(roles, 'VAL')
    n1, a1 = recipe[1] == '1', recipe[3] == '1'
    scaling = features[:, train].reshape(-1, features.shape[-1]) if n1 else features[0, train]
    mean, std = scaling.mean(0), scaling.std(0)
    std = np.where(std < 1e-6, 1., std)
    x = features[:, train].reshape(-1, features.shape[-1]) if a1 else features[0, train]
    views = len(features) if a1 else 1
    y = np.tile(corpus.labels[train], views)
    weights = np.tile(acquisition_weights(corpus.role_samples(train, 'TRAIN')) / views, views)
    if not np.isclose(weights.sum(), len(train)):
        raise ValueError('Physical-observation weight was not conserved')
    rows = []
    for c in cs:
        began = time.perf_counter()
        model = LogisticRegression(C=c, solver='lbfgs', max_iter=2000, tol=1e-5)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit((x - mean) / std, y, sample_weight=weights)
        failures = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
        if failures or np.any(model.n_iter_ >= 2000):
            raise RuntimeError(f'{identifier}: logistic fit failed to converge: {failures}')
        p = probabilities(((features[:, val] - mean) / std) @ model.coef_.T + model.intercept_)
        metrics = [score(corpus.labels[val], case) for case in p]
        losses = [balanced_loss(corpus.labels[val], case, corpus.role_samples(val, 'VAL')) for case in p]
        row = dict(id=identifier, recipe=recipe, C=c, VAL=metrics[0]['macro_f1'],
                   VAL_worst=min(v['macro_f1'] for v in metrics), VAL_logloss=max(losses),
                   VAL_nominal_logloss=losses[0],
                   dimension=features.shape[-1], training_views=views, evaluation_views=len(features),
                   iterations=int(model.n_iter_.max()), fit_seconds=time.perf_counter() - began,
                   model=model, mean=mean, std=std)
        rows.append(row)
    return rows


def select(rows):
    best = max(r['VAL_worst'] for r in rows)
    tied = [r for r in rows if r['VAL_worst'] >= best - 1e-12]
    nominal = max(r['VAL'] for r in tied)
    tied = [r for r in tied if r['VAL'] >= nominal - 1e-12]
    return min(tied, key=lambda r: (r['VAL_logloss'], r['C'], r['id'], r['recipe']))


def public(row):
    return {k: v for k, v in row.items() if k not in ('model', 'mean', 'std', 'features')}


def evaluate(corpus, roles, row, features, destination):
    test = corpus.indices(roles, 'TEST')
    model, mean, std = row['model'], row['mean'], row['std']
    p = probabilities(((features[:, test] - mean) / std) @ model.coef_.T + model.intercept_)
    metrics = [score(corpus.labels[test], case) for case in p]
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / 'predictions.npz', probabilities=p,
                        sample_ids=[corpus.samples[i]['sample_id'] for i in test],
                        acquisitions=[corpus.samples[i]['acquisition_id'] for i in test], labels=corpus.labels[test])
    beta = model.coef_ / std
    np.savez_compressed(destination / 'equation.npz', beta=beta, intercept=model.intercept_ - beta @ mean,
                        TRAIN_reference=mean)
    result = dict(**public(row), TEST=metrics[0]['macro_f1'], TEST_worst=min(m['macro_f1'] for m in metrics),
                  TEST_case_metrics=metrics, TEST_acquisitions=len({corpus.samples[i]['acquisition_id'] for i in test}),
                  prediction_file=str(destination / 'predictions.npz'), equation_file=str(destination / 'equation.npz'),
                  uncertainty_scope='fixed model and observed acquisitions; repeated folds are dependent')
    save(destination / 'result.json', result)
    return result
