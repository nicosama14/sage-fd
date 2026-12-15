"""Reconstruct KAIST inputs and grouped full-coverage baselines."""

import argparse
from collections import Counter
import hashlib
import io
from pathlib import Path
import sys
import time

import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'studies/cwru'), str(ROOT / 'scripts')]

from common import balanced_loss, digest, log, read, save, sha256, split_rows
from refinement import nominal_select, uniform
from xgsfd.features import mean_features
from xgsfd.metrics import acquisition_weights, score
from xgsfd.model import probabilities
from xgsfd.regions import finite_cases
from xgsfd.signal import native_psd

DATASET = 'KAIST'
MANIFEST = ROOT / 'manifests/data.json'
CONFIG = Path(__file__).with_name('protocol_crossdataset.json')
SOURCE_FOLDERS = ()
OUTPUT = ROOT / 'outputs/table8/base/KAIST'
LABELS = {
    'Normal': 'healthy',
    'Unbalance': 'imbalance',
    'Unbalalnce': 'imbalance',
    'Misalign': 'misalignment',
    'BPFI': 'bearing_inner_race',
    'BPFO': 'bearing_outer_race',
}
BAND_REGULARIZATION = (0.01, 0.1, 1.0, 10.0)
L1_FRACTIONS = (0.75, 0.5, 0.25, 0.125, 0.0625)
METHODS = ('full_psd_l1', 'log_spaced', 'full_uniform', 'uniform_replay')


def recordings(folders):
    sources = {}
    hashes = {}
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in sorted(folder.glob('*.mat')):
            checksum = sha256(path)
            if path.stem in hashes and hashes[path.stem] != checksum:
                raise ValueError(f'Conflicting raw copies: {path.stem}')
            sources.setdefault(path.stem, path)
            hashes[path.stem] = checksum
    return [(stem, sources[stem], hashes[stem]) for stem in sorted(sources)]


def verify_psd(path, settings, checksums):
    signal = loadmat(path, variable_names=['Signal'], simplify_cells=True)['Signal']
    waveform = signal['y_values']['values']
    fs = settings['fs_hz']
    channels = len(settings['channels'])
    bins = settings['frequency_bins']
    if (waveform.ndim != 2 or waveform.shape[1] != channels or not len(waveform)
            or len(waveform) % fs or not np.isclose(signal['x_values']['increment'], 1 / fs)):
        raise ValueError(f'Unexpected sampling or channel layout: {path}')

    psd = np.empty((len(waveform) // fs, channels, bins, 5), dtype=np.float32)
    for second, samples in enumerate(waveform.reshape(-1, fs, channels)):
        for channel in range(channels):
            psd[second, channel] = native_psd(samples[:, channel], settings)

    with io.BytesIO() as buffer:
        np.save(buffer, psd, allow_pickle=False)
        checksum = hashlib.sha256(buffer.getbuffer()).hexdigest()
    if checksum not in checksums:
        raise ValueError(f'Reconstructed PSD has no frozen checksum match: {path.stem} ({checksum})')
    return psd.astype(np.float64).mean(axis=-1), checksum


def prepare(output, folders):
    manifest = read(MANIFEST)
    config = read(CONFIG)
    settings = manifest['datasets'][DATASET]['settings']
    expected = {entry['sha256']: entry['path'] for entry in manifest['files']
                if f'/prepared/{DATASET}/psd/' in entry['path']}
    files = recordings(folders)
    if len(files) != len(expected) or len(expected) != 45:
        raise ValueError('Expected exactly 45 distinct KAIST records and frozen PSD hashes')
    output.mkdir(parents=True, exist_ok=False)
    partial = output / 'mean_psd.partial.npy'
    averages = np.lib.format.open_memmap(
        partial, mode='w+', dtype=np.float64,
        shape=(4500, len(settings['channels']), settings['frequency_bins']),
    )
    parents = []
    used = set()
    start = 0
    for stem, path, raw_hash in files:
        condition, state, *_ = stem.split('_')
        label = settings['labels'].index(LABELS[state])
        mean, verified_hash = verify_psd(path, settings, expected)
        if verified_hash in used:
            raise ValueError(f'Frozen spectrum reused by more than one acquisition: {stem}')
        used.add(verified_hash)
        stop = start + len(mean)
        averages[start:stop] = mean
        parents.append(dict(acquisition_id=f'kaist::{stem}', class_id=label, condition=condition,
                            start=start, stop=stop, raw_path=str(path), raw_sha256=raw_hash,
                            frozen_psd_sha256=verified_hash, frozen_psd_path=expected[verified_hash]))
        start = stop
        if len(parents) % 10 == 0:
            log(phase='verified_kaist_acquisitions', count=len(parents))
    if start != len(averages) or used != set(expected):
        raise ValueError('Reconstructed corpus is incomplete')
    averages.flush()
    del averages
    cache = output / 'mean_psd.npy'
    partial.rename(cache)

    splits = [
        fold
        for seed in config['datasets'][DATASET]['split_seeds']
        for fold in split_rows(parents, seed, config['folds'], config['validation_fraction'])
    ]
    if len({digest(split['roles']) for split in splits}) != 18:
        raise ValueError('Expected 18 distinct acquisition splits')
    for split in splits:
        counts = Counter(split['roles'].values())
        if counts != {'TRAIN': 21, 'VAL': 9, 'TEST': 15}:
            raise ValueError(f'Unexpected split counts: {split["id"]}: {counts}')
    save(output / 'splits.json', splits)
    report = dict(status='COMPLETE', dataset=DATASET, acquisitions=parents, physical_seconds=start,
                  verified_frozen_psd_count=len(used), grouped_folds=len(splits), settings=settings,
                  cache_sha256=sha256(cache), splits_sha256=sha256(output / 'splits.json'),
                  data_manifest_sha256=sha256(MANIFEST), split_config_sha256=sha256(CONFIG),
                  code_sha256=sha256(__file__), historical_fold_file_available=False)
    save(output / 'reconstruction.json', report)
    log(phase='kaist_reconstruction_complete', acquisitions=len(parents),
        physical_seconds=start, grouped_folds=len(splits), output=str(output))


class Prepared:
    def __init__(self, output):
        self.report = read(output / 'reconstruction.json')
        self.splits = read(output / 'splits.json')
        self.psd = np.load(output / 'mean_psd.npy', mmap_mode='r')
        if (self.report['status'] != 'COMPLETE'
                or self.report['cache_sha256'] != sha256(output / 'mean_psd.npy')
                or self.report['splits_sha256'] != sha256(output / 'splits.json')):
            raise ValueError('Prepared inputs failed integrity checks')
        self.parents = self.report['acquisitions']
        self.settings = self.report['settings']
        self.classes = len(self.settings['labels'])
        self.config = read(CONFIG)
        if self.report['split_config_sha256'] != sha256(CONFIG):
            raise ValueError('Historical split configuration changed after preparation')
        self.features = {}

    def role(self, fold, role):
        indices, records = [], []
        for record in self.parents:
            if fold['roles'][record['acquisition_id']] == role:
                for index in range(record['start'], record['stop']):
                    indices.append(index)
                    records.append(dict(role=role, acquisition_id=record['acquisition_id'],
                                        class_id=record['class_id']))
        return np.array(indices), np.array([r['class_id'] for r in records]), records

    def descriptor_views(self, bounds, family, local):
        channels = len(self.settings['channels'])
        geometry = [bounds] * channels
        key = digest([geometry, family, local])
        if key not in self.features:
            cases = finite_cases(geometry, self.settings['frequency_bins'], local)
            self.features[key] = np.stack([
                np.concatenate([
                    mean_features(self.psd[:, channel], intervals, family).reshape(len(self.psd), -1)
                    for channel, intervals in enumerate(case['channel_intervals'])
                ], axis=1)
                for case in cases
            ]).astype(np.float64)
        return self.features[key]


def scaling(x):
    mean, std = x.mean(axis=0), x.std(axis=0)
    return mean, np.where(std < 1e-6, 1.0, std)


def log_spectrum(psd):
    flat = psd.reshape(len(psd), -1)
    np.maximum(flat, 1e-30, out=flat)
    np.log10(flat, out=flat)
    flat *= 10
    return flat


def sparse_solution(x, targets, weights, alpha, warm):
    """Solve multinomial L1 on a working set and check all bins for optimality."""
    n, d = x.shape
    classes = targets.shape[1]
    weights = weights / n
    coef, intercept = warm
    active = np.flatnonzero(np.any(coef != 0, axis=0))
    tolerance = max(1e-7, alpha * 2e-3)

    def residual(logits):
        lse = logsumexp(logits, axis=1)
        loss = weights @ (lse - (targets * logits).sum(axis=1))
        errors = (np.exp(logits - lse[:, None]) - targets) * weights[:, None]
        return loss, errors

    for step in range(32):
        if len(active):
            columns = np.ascontiguousarray(x[:, active])
            count = len(active)
            start = coef[:, active]
            initial = np.r_[np.maximum(start, 0).ravel(), np.maximum(-start, 0).ravel(), intercept[:-1]]

            def objective(vector):
                positive, negative = vector[:2 * classes * count].reshape(2, classes, count)
                bias = np.r_[vector[-(classes - 1):], 0]
                loss, errors = residual(columns @ (positive - negative).T + bias)
                gradient = errors.T @ columns
                return loss + alpha * (positive.sum() + negative.sum()), np.r_[
                    (gradient + alpha).ravel(), (-gradient + alpha).ravel(), errors.sum(0)[:-1]
                ]

            bounds = [(0, None)] * (2 * classes * count) + [(None, None)] * (classes - 1)
            result = minimize(objective, initial, method='L-BFGS-B', jac=True, bounds=bounds,
                              options={'maxiter': 3000, 'ftol': 1e-14, 'gtol': tolerance / 10})
            if not result.success:
                raise RuntimeError(f'Sparse optimizer failed: {result.message}')
            positive, negative = result.x[:2 * classes * count].reshape(2, classes, count)
            coef = np.zeros((classes, d))
            coef[:, active] = positive - negative
            intercept = np.r_[result.x[-(classes - 1):], 0.]
            logits = columns @ coef[:, active].T + intercept
        else:
            logits = np.broadcast_to(intercept, targets.shape)
        loss, errors = residual(logits)
        gradient = errors.T @ x
        violation = np.where(coef != 0, np.abs(gradient + alpha * np.sign(coef)),
                             np.maximum(np.abs(gradient) - alpha, 0))
        maximum = float(max(violation.max(), np.abs(errors.sum(0)).max()))
        if maximum <= tolerance:
            return coef, intercept, dict(kkt_max=maximum, tolerance=tolerance, working_set_steps=step + 1,
                                         objective=float(loss + alpha * np.abs(coef).sum()))
        excluded = violation.max(axis=0)
        excluded[active] = 0
        new = np.flatnonzero(excluded > tolerance)
        if not len(new):
            raise RuntimeError(f'Active-set solution failed the KKT check: {maximum:g} > {tolerance:g}')
        active = np.union1d(active, new[np.argsort(-excluded[new], kind='stable')[:64]])
    raise RuntimeError('Sparse optimizer did not pass the full-spectrum KKT check')


def sparse_candidates(data, train, val):
    train_indices, y_train, train_samples = train
    val_indices, y_val, val_samples = val
    x, validation = log_spectrum(data.psd[train_indices]), log_spectrum(data.psd[val_indices])
    mean, std = scaling(x)
    x -= mean
    x /= std
    validation -= mean
    validation /= std
    weights = acquisition_weights(train_samples)
    targets = np.eye(data.classes)[y_train]
    alpha_max = np.abs(((1 / data.classes - targets) * weights[:, None]).T @ x).max() / len(x)
    warm = (np.zeros((data.classes, x.shape[1])), np.zeros(data.classes))
    for fraction in L1_FRACTIONS:
        began = time.perf_counter()
        alpha = float(alpha_max * fraction)
        coef, intercept, check = sparse_solution(x, targets, weights, alpha, warm)
        warm = coef, intercept
        p = probabilities(validation @ coef.T + intercept)
        active = int(np.any(coef != 0, axis=0).sum())
        info = dict(id='full_psd_l1', recipe='N0A0', C=1 / (len(x) * alpha), alpha=alpha,
                    alpha_fraction=fraction, dimension=active, candidate_bins=x.shape[1],
                    active_coefficients=int(np.count_nonzero(coef)), VAL=score(y_val, p)['macro_f1'],
                    VAL_nominal_logloss=balanced_loss(y_val, p, val_samples),
                    fit_seconds=time.perf_counter() - began, **check)
        yield info, (coef, intercept, mean, std)


def descriptor_candidates(data, train, val, method):
    train_indices, y_train, train_samples = train
    val_indices, y_val, val_samples = val
    bins = data.settings['frequency_bins']
    if method == 'log_spaced':
        frequency_edges = np.geomspace(data.settings['min_hz'], data.settings['max_hz'], 3)
        cuts = np.ceil(frequency_edges / 2).astype(int) - 1
        cuts[-1] = bins
        bounds = np.column_stack([cuts[:-1], cuts[1:]]).tolist()
        options = [(bounds, False, ('N0A0',))]
    else:
        options = [(uniform(bins, 2), False, ('N0A0',))]
        if method == 'uniform_replay':
            local = [[center - 16, center + 16] for center in (bins // 4, 3 * bins // 4)]
            options.append((local, True, ('N0A0', 'N1A0', 'N0A1', 'N1A1')))
    for bounds, local, recipes in options:
        for family in data.config[DATASET]['families']:
            views = data.descriptor_views(bounds, family, local)
            for recipe in recipes:
                n1, a1 = recipe[1] == '1', recipe[3] == '1'
                moment = views[:, train_indices] if n1 else views[0:1, train_indices]
                mean, std = scaling(moment.reshape(-1, views.shape[-1]))
                x = views[:, train_indices] if a1 else views[0:1, train_indices]
                weights = np.tile(acquisition_weights(train_samples) / len(x), len(x))
                x = (x.reshape(-1, views.shape[-1]) - mean) / std
                y = np.tile(y_train, len(weights) // len(y_train))
                validation = (views[0, val_indices] - mean) / std
                for c in BAND_REGULARIZATION:
                    began = time.perf_counter()
                    model = LogisticRegression(C=c, solver='lbfgs', max_iter=8000, tol=1e-5)
                    model.fit(x, y, sample_weight=weights)
                    if model.n_iter_.max() >= 8000:
                        raise RuntimeError('Band baseline did not converge')
                    p = probabilities(validation @ model.coef_.T + model.intercept_)
                    name = ('local' if local else 'full') + '__' + family
                    info = dict(id=name, family=family, recipe=recipe, bounds=bounds, local=local,
                                C=c, dimension=views.shape[-1], VAL=score(y_val, p)['macro_f1'],
                                VAL_nominal_logloss=balanced_loss(y_val, p, val_samples),
                                iterations=int(model.n_iter_.max()), fit_seconds=time.perf_counter() - began)
                    yield info, (model.coef_, model.intercept_, mean, std)


def preflight(output):
    if (output / 'preflight.json').exists():
        raise FileExistsError(output / 'preflight.json')
    data = Prepared(output)
    fold = data.splits[0]
    train, val = (data.role(fold, role) for role in ('TRAIN', 'VAL'))
    x = log_spectrum(data.psd[train[0]])[:, np.arange(0, 20000, 200)].copy()
    mean, std = scaling(x)
    x = (x - mean) / std
    weights = acquisition_weights(train[2])
    targets = np.eye(data.classes)[train[1]]
    alpha = float(np.abs(((1 / data.classes - targets) * weights[:, None]).T @ x).max()
                  / len(x) * 0.125)
    coef, intercept, check = sparse_solution(x, targets, weights, alpha,
                                             (np.zeros((data.classes, x.shape[1])), np.zeros(data.classes)))
    sklearn = LogisticRegression(C=1 / (len(x) * alpha), solver='saga', penalty='l1',
                                 max_iter=10000, tol=1e-7, random_state=1729)
    sklearn.fit(x, train[1], sample_weight=weights)
    if sklearn.n_iter_.max() >= 10000:
        raise RuntimeError('Independent SAGA comparison did not converge')
    p = probabilities(x @ coef.T + intercept)
    difference = float(np.max(np.abs(p - sklearn.predict_proba(x))))
    if difference > 0.002 or not np.any(coef):
        raise RuntimeError(f'Independent SAGA comparison disagreed: {difference:g}')

    rows = {}
    for method in METHODS:
        source = sparse_candidates(data, train, val) if method == 'full_psd_l1' else (
            descriptor_candidates(data, train, val, method))
        rows[method] = [info for info, _ in source]
        log(phase='kaist_preflight_candidates', method=method, candidates=len(rows[method]),
            seconds=round(sum(result['fit_seconds'] for result in rows[method]), 2),
            active=[row['dimension'] for row in rows[method]] if method == 'full_psd_l1' else None)
    save(output / 'preflight.json', dict(status='PASS', fold=fold['id'], train_observations=len(train[0]),
                                        validation_observations=len(val[0]), heldout_scored=False,
                                        independent_saga_max_probability_difference=difference,
                                        independent_saga_iterations=int(sklearn.n_iter_.max()),
                                        solver_check=check, candidates=rows, code_sha256=sha256(__file__)))


def write_npz(path, values):
    temporary = path.with_suffix('.partial.npz')
    np.savez_compressed(temporary, **values)
    temporary.replace(path)


def fit(output):
    preflight_path = output / 'preflight.json'
    pilot = read(preflight_path)
    if pilot['status'] != 'PASS' or pilot['heldout_scored']:
        raise ValueError('A successful TRAIN/VAL preflight is required')
    lock_path = output / 'selection_lock.json'
    if lock_path.exists() or (output / 'summary.json').exists():
        raise FileExistsError('Selections already locked')
    data = Prepared(output)
    selection_hashes = {}
    code_hash = sha256(__file__)
    for fold in data.splits:
        folder = output / 'fits' / fold['id']
        folder.mkdir(parents=True, exist_ok=True)
        weights_path = folder / 'models.npz'
        decisions_path = folder / 'selection.json'
        if decisions_path.exists():
            decisions = read(decisions_path)
            if (decisions['code_sha256'] != code_hash or decisions['models_sha256'] != sha256(weights_path)
                    or decisions['roles_sha256'] != digest(fold['roles'])):
                raise ValueError(f'Cannot resume incompatible fold {fold["id"]}')
        else:
            train, val = (data.role(fold, role) for role in ('TRAIN', 'VAL'))
            choices, diagnostics, weights = {}, {}, {}
            begin = time.perf_counter()
            for method in METHODS:
                source = sparse_candidates(data, train, val) if method == 'full_psd_l1' else (
                    descriptor_candidates(data, train, val, method))
                candidates = list(source)
                infos = [info for info, _ in candidates]
                winner = nominal_select(infos)
                selected = next(model for info, model in candidates if info is winner)
                for field, values in zip(('coef', 'intercept', 'mean', 'std'), selected, strict=True):
                    weights[f'{method}__{field}'] = values
                choices[method] = winner
                diagnostics[method] = infos
            write_npz(weights_path, weights)
            save(decisions_path, dict(choices=choices, candidates=diagnostics, code_sha256=code_hash,
                                      roles_sha256=digest(fold['roles']), models_sha256=sha256(weights_path),
                                      TEST_used_for_selection=False))
            log(phase='kaist_fold_fitted', fold=fold['id'], seconds=round(time.perf_counter() - begin, 2),
                l1_active=choices['full_psd_l1']['dimension'])
        selection_hashes[fold['id']] = sha256(decisions_path)
    save(lock_path, dict(status='ALL_SELECTIONS_FROZEN_BEFORE_TEST', mean_psd_sha256=data.report['cache_sha256'],
                         splits_sha256=data.report['splits_sha256'], preflight_sha256=sha256(preflight_path),
                         code_sha256=code_hash, selection_files=selection_hashes))


def evaluate(output):
    from paired_bootstrap import repeated_recording_interval

    summary_path = output / 'summary.json'
    if summary_path.exists():
        raise FileExistsError(summary_path)
    data = Prepared(output)
    lock_path = output / 'selection_lock.json'
    lock = read(lock_path)
    if (lock['status'] != 'ALL_SELECTIONS_FROZEN_BEFORE_TEST'
            or lock['code_sha256'] != sha256(__file__)
            or lock['splits_sha256'] != data.report['splits_sha256']
            or lock['mean_psd_sha256'] != data.report['cache_sha256']):
        raise ValueError('Evaluation does not match the frozen selection')
    seeds = data.config['datasets'][DATASET]['split_seeds']
    repetitions = {seed: index for index, seed in enumerate(seeds)}
    visited = np.zeros((len(seeds), len(data.psd)), dtype=bool)
    predictions = {name: np.empty((len(seeds), len(data.psd), data.classes)) for name in METHODS}
    labels = np.empty(len(data.psd), dtype=int)
    acquisitions = np.empty(len(data.psd), dtype='<U48')
    seconds = np.empty(len(data.psd), dtype=int)
    for parent in data.parents:
        start, stop = parent['start'], parent['stop']
        labels[start:stop] = parent['class_id']
        acquisitions[start:stop] = parent['acquisition_id']
        seconds[start:stop] = np.arange(stop - start)

    choices = {}
    for fold in data.splits:
        folder = output / 'fits' / fold['id']
        weights_path = folder / 'models.npz'
        decisions_path = folder / 'selection.json'
        frozen = read(decisions_path)
        if (sha256(decisions_path) != lock['selection_files'][fold['id']]
                or sha256(weights_path) != frozen['models_sha256']
                or frozen['roles_sha256'] != digest(fold['roles']) or frozen['TEST_used_for_selection']):
            raise ValueError(f'Fit integrity check failed: {fold["id"]}')
        repetition = repetitions[fold['seed']]
        indices, _, _ = data.role(fold, 'TEST')
        if visited[repetition, indices].any():
            raise ValueError('An acquisition was scored twice in one repetition')
        visited[repetition, indices] = True
        choices[fold['id']] = frozen['choices']
        with np.load(weights_path, allow_pickle=False) as saved:
            for method, choice in frozen['choices'].items():
                coef, intercept, mean, std = [saved[f'{method}__{field}']
                                             for field in ('coef', 'intercept', 'mean', 'std')]
                if method == 'full_psd_l1':
                    active = np.flatnonzero(np.any(coef != 0, axis=0))
                    x = log_spectrum(data.psd[indices])[:, active]
                    p = probabilities(((x - mean[active]) / std[active]) @ coef[:, active].T + intercept)
                else:
                    x = data.descriptor_views(choice['bounds'], choice['family'], choice['local'])[0, indices]
                    p = probabilities(((x - mean) / std) @ coef.T + intercept)
                predictions[method][repetition, indices] = p
    if not visited.all():
        raise ValueError('OOF predictions are incomplete')
    rows = {}
    for method, p in predictions.items():
        aggregate = [score(labels, repetition) for repetition in p]
        rows[method] = dict(mean_macro_f1=float(np.mean([r['macro_f1'] for r in aggregate])),
                            active_features_by_fold=[entry[method]['dimension'] for entry in choices.values()],
                            per_repetition=aggregate)
    contrasts = {
        method + '_minus_' + comparator: repeated_recording_interval(
            predictions[method], predictions[comparator], labels, acquisitions,
            draws=data.config['bootstrap_draws'], seed=30730)
        for method, comparator in (('log_spaced', 'full_uniform'), ('log_spaced', 'uniform_replay'),
                                   ('full_psd_l1', 'uniform_replay'))
    }
    preds_path = output / 'predictions.npz'
    ids = np.array([f'KAIST|{record}|second={second}|all_channels'
                    for record, second in zip(acquisitions, seconds, strict=True)])
    write_npz(preds_path, dict(predictions, labels=labels, acquisitions=acquisitions,
                               sample_ids=ids, repetition_seeds=seeds))
    uniform_expected = 69.08
    reproduced = round(100 * rows['uniform_replay']['mean_macro_f1'], 2) == uniform_expected
    save(summary_path, dict(status='COMPLETE', selection_lock_sha256=sha256(lock_path),
                            predictions_sha256=sha256(preds_path), acquisition_count=len(data.parents),
                            grouped_folds=len(data.splits), rows=rows, paired_intervals=contrasts,
                            historical_uniform_check=dict(reproduced_at_reported_precision=reproduced,
                                                          expected_percent=uniform_expected),
                            historical_ig_predictions_available=False))
    log(phase='kaist_evaluation_complete', historical_uniform_reproduced=reproduced,
        macro_f1_percent={method: round(row['mean_macro_f1'] * 100, 4) for method, row in rows.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'preflight', 'fit', 'evaluate'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--raw', type=Path, nargs='+', default=SOURCE_FOLDERS)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.output.resolve(), args.raw)
    else:
        with threadpool_limits(limits=4):
            {'preflight': preflight, 'fit': fit, 'evaluate': evaluate}[args.action](args.output.resolve())


if __name__ == '__main__':
    main()
