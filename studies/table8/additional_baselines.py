"""Evaluate grouped full-coverage and L1 baselines on MD-CF and MAFAULDA."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import time

from kaist_baselines import (
    DATASET as LEGACY_CONFIG_KEY, MANIFEST, ROOT, Prepared, descriptor_candidates,
    digest, log, log_spectrum, nominal_select, np, probabilities, read, score,
    sha256, sparse_candidates, split_rows, threadpool_limits, write_npz, save,
)
from paired_bootstrap import repeated_recording_interval
import kaist_baselines


BUILD = ROOT / 'outputs/table8'
CONFIGS = {
    'MD-CF': ('protocol_md_cf.json', 'protocol_md_cf_continuation.json'),
    'MAFAULDA': ('protocol_crossdataset.json',),
}
PREPARED = {'MD-CF': BUILD / 'native/MD-CF', 'MAFAULDA': BUILD / 'native/MAFAULDA'}
OUTPUT = {'MD-CF': BUILD / 'base/MD-CF', 'MAFAULDA': BUILD / 'base/MAFAULDA'}
EXPECTED = {'MD-CF': (66, 5280), 'MAFAULDA': (1175, 5875)}


def split_protocol(dataset):
    paths = [Path(__file__).with_name(name) for name in CONFIGS[dataset]]
    configs = [read(path) for path in paths]
    if dataset == 'MD-CF':
        seeds = [seed for config in configs for seed in config['cv_split_seeds']]
        return seeds, configs[0]['cv_folds'], configs[0]['cv_validation_fraction'], configs[0], paths
    config = configs[0]
    seeds = config['datasets'][dataset]['split_seeds']
    return seeds, config['folds'], config['validation_fraction'], {
        **config, 'families': config[dataset]['families'],
    }, paths


class Inputs(Prepared):
    def __init__(self, dataset):
        path = PREPARED[dataset]
        self.report = read(path / 'reconstruction.json')
        self.splits = read(path / 'splits.json')
        self.psd = np.load(path / 'mean_psd.npy', mmap_mode='r', allow_pickle=False)
        self.parents = self.report['acquisitions']
        self.settings = self.report['settings']
        self.classes = len(self.settings['labels'])
        self.features = {}
        self.seeds, folds, fraction, config, paths = split_protocol(dataset)
        self.config = {**config, LEGACY_CONFIG_KEY: {'families': config['families']}}
        self.method_names = ['full_psd_l1', 'log_spaced', 'full_uniform']
        if dataset == 'MAFAULDA':
            self.method_names.extend(('log_spaced_2ch', 'full_uniform_2ch'))
        self.channels = tuple(range(len(self.settings['channels'])))
        self.inputs = {
            'reconstruction': sha256(path / 'reconstruction.json'),
            'splits': sha256(path / 'splits.json'),
            'mean_psd': sha256(path / 'mean_psd.npy'),
            'data_manifest': sha256(MANIFEST),
            'split_configs': {str(p.relative_to(ROOT)): sha256(p) for p in paths},
            'driver': sha256(__file__),
            'baseline_core': sha256(kaist_baselines.__file__),
        }
        if (self.report['status'] != 'COMPLETE' or self.report['dataset'] != dataset
                or self.inputs['splits'] != self.report['splits_sha256']
                or self.inputs['mean_psd'] != self.report['cache_sha256']
                or (len(self.parents), len(self.psd)) != EXPECTED[dataset]
                or self.settings != read(MANIFEST)['datasets'][dataset]['settings']
                or self.psd.shape != (len(self.psd), len(self.channels), self.settings['frequency_bins'])):
            raise ValueError(f'{dataset}: reconstructed input integrity check failed')
        if dataset == 'MD-CF':
            frozen_hashes = {entry['sha256'] for entry in read(MANIFEST)['files']
                             if '/MD-CF/psd/' in entry['path']}
            if {parent['frozen_psd_sha256'] for parent in self.parents} != frozen_hashes:
                raise ValueError('MD-CF: one or more frozen PSDs failed verification')
        cursor = 0
        for row in self.parents:
            if row['start'] != cursor or row['stop'] <= cursor:
                raise ValueError('Prepared acquisition rows must be consecutive and nonempty')
            cursor = row['stop']
        if cursor != len(self.psd):
            raise ValueError('Prepared acquisition rows do not cover all observations')
        expected = [fold for seed in self.seeds for fold in split_rows(self.parents, seed, folds, fraction)]
        if self.splits != expected or len({digest(f['roles']) for f in expected}) != 18:
            raise ValueError('Prepared partitions differ from the configured grouped split protocol')

    def candidates(self, train, val, name):
        if name == 'full_psd_l1':
            yield from sparse_candidates(self, train, val)
            return
        geometry = name.removesuffix('_2ch')
        subsets = combinations(self.channels, 2) if name.endswith('_2ch') else (self.channels,)
        for channels in subsets:
            for info, model in descriptor_candidates(Bands(self, channels), train, val, geometry):
                yield {**info, 'channels': list(channels)}, model


class Bands:
    def __init__(self, inputs, channels):
        self.inputs = inputs
        self.channels = tuple(channels)
        self.settings = inputs.settings
        self.config = inputs.config

    def descriptor_views(self, bounds, family, local):
        views = self.inputs.descriptor_views(bounds, family, local)
        all_channels = self.inputs.channels
        if self.channels == all_channels:
            return views
        reshaped = views.reshape(*views.shape[:2], len(all_channels), -1)
        return reshaped[:, :, self.channels].reshape(*views.shape[:2], -1)


def candidates(data, fold):
    train, val = (data.role(fold, role) for role in ('TRAIN', 'VAL'))
    for method in data.method_names:
        yield method, list(data.candidates(train, val, method))


def preflight(dataset, data):
    fold = data.splits[0]
    for method, options in candidates(data, fold):
        dimensions = [row['dimension'] for row, _ in options]
        log(dataset=dataset, stage='TRAIN_VAL_preflight', fold=fold['id'], method=method,
            candidates=len(options), dimensions=sorted(set(dimensions)))


def fit(dataset, data, output):
    lock_path = output / 'selection_lock.json'
    if lock_path.exists() or (output / 'summary.json').exists():
        raise FileExistsError('All fold selections have already been locked')
    assignments = {}
    for fold in data.splits:
        start = time.perf_counter()
        folder = output / 'fits' / fold['id']
        folder.mkdir(parents=True, exist_ok=True)
        equations_path = folder / 'models.npz'
        selection_path = folder / 'selection.json'
        role_hash = digest(fold['roles'])
        if selection_path.exists():
            decision = read(selection_path)
            if (decision['inputs'] != data.inputs or decision['roles_sha256'] != role_hash
                    or decision['models_sha256'] != sha256(equations_path) or decision['test_used']):
                raise ValueError(f'Cannot resume incompatible fold {fold["id"]}')
        else:
            choices, diagnostics, equations = {}, {}, {}
            for method, options in candidates(data, fold):
                infos = [info for info, _ in options]
                selected = nominal_select(infos)
                model = next(model for info, model in options if info is selected)
                for field, values in zip(('coef', 'intercept', 'mean', 'std'), model, strict=True):
                    equations[f'{method}__{field}'] = values
                choices[method] = selected
                diagnostics[method] = infos
            write_npz(equations_path, equations)
            decision = dict(inputs=data.inputs, roles_sha256=role_hash, test_used=False,
                            models_sha256=sha256(equations_path), choices=choices, candidates=diagnostics)
            save(selection_path, decision)
        assignments[fold['id']] = sha256(selection_path)
        log(dataset=dataset, stage='fold_fitted', fold=fold['id'],
            seconds=round(time.perf_counter() - start, 2),
            active_l1=decision['choices']['full_psd_l1']['dimension'])
    save(lock_path, dict(status='ALL_SELECTIONS_FROZEN_BEFORE_TEST',
                         inputs=data.inputs, selections=assignments))


def evaluate(dataset, data, output):
    summary_path = output / 'summary.json'
    if summary_path.exists():
        raise FileExistsError(summary_path)
    lock_path = output / 'selection_lock.json'
    lock = read(lock_path)
    if (lock['status'] != 'ALL_SELECTIONS_FROZEN_BEFORE_TEST' or lock['inputs'] != data.inputs
            or lock['selections'].keys() != {f['id'] for f in data.splits}):
        raise ValueError('Evaluation inputs do not match the frozen TRAIN/VAL selections')
    repeats = {seed: i for i, seed in enumerate(data.seeds)}
    predictions = {
        method: np.full((len(repeats), len(data.psd), data.classes), np.nan)
        for method in data.method_names
    }
    assigned = np.zeros((len(repeats), len(data.psd)), dtype=bool)
    labels = np.empty(len(data.psd), dtype=int)
    acquisitions = np.empty(len(data.psd), dtype='<U128')
    seconds = np.empty(len(data.psd), dtype=int)
    for parent in data.parents:
        first, last = parent['start'], parent['stop']
        labels[first:last] = parent['class_id']
        acquisitions[first:last] = parent['acquisition_id']
        seconds[first:last] = np.arange(last - first)
    choices = {}
    for fold in data.splits:
        folder = output / 'fits' / fold['id']
        selection_path, model_path = folder / 'selection.json', folder / 'models.npz'
        decision = read(selection_path)
        if (sha256(selection_path) != lock['selections'][fold['id']] or decision['test_used']
                or sha256(model_path) != decision['models_sha256']
                or digest(fold['roles']) != decision['roles_sha256']):
            raise ValueError(f'Fit integrity check failed for {fold["id"]}')
        rep = repeats[fold['seed']]
        indices, _, _ = data.role(fold, 'TEST')
        if assigned[rep, indices].any():
            raise ValueError('Duplicate OOF samples')
        assigned[rep, indices] = True
        choices[fold['id']] = decision['choices']
        with np.load(model_path, allow_pickle=False) as models:
            for method, choice in decision['choices'].items():
                coef, bias, mean, std = [models[f'{method}__{field}']
                                         for field in ('coef', 'intercept', 'mean', 'std')]
                if method == 'full_psd_l1':
                    active = np.flatnonzero(np.any(coef != 0, axis=0))
                    x = log_spectrum(data.psd[indices])[:, active]
                    coef, mean, std = coef[:, active], mean[active], std[active]
                else:
                    x = Bands(data, choice['channels']).descriptor_views(
                        choice['bounds'], choice['family'], choice['local'])[0, indices]
                predictions[method][rep, indices] = probabilities(((x - mean) / std) @ coef.T + bias)
    if not assigned.all() or any(not np.allclose(p.sum(axis=-1), 1) for p in predictions.values()):
        raise ValueError('Incomplete or invalid OOF predictions')
    scores = {name: [score(labels, p) for p in runs] for name, runs in predictions.items()}
    comparisons = [('log_spaced', 'full_uniform'), ('full_psd_l1', 'full_uniform')]
    if dataset == 'MAFAULDA':
        comparisons.append(('log_spaced_2ch', 'full_uniform_2ch'))
    seed = data.config['permutation_seed'] + 1
    intervals = {
        f'{a}_minus_{b}': repeated_recording_interval(
            predictions[a], predictions[b], labels, acquisitions,
            draws=data.config['bootstrap_draws'], seed=seed)
        for a, b in comparisons
    }
    prediction_path = output / 'predictions.npz'
    write_npz(prediction_path, {**predictions, 'labels': labels, 'acquisitions': acquisitions,
                               'seconds': seconds, 'repetition_seeds': data.seeds})
    means = {name: float(np.mean([r['macro_f1'] for r in runs])) for name, runs in scores.items()}
    historical_uniform = {'MD-CF': 78.55, 'MAFAULDA': 99.89}[dataset]
    save(summary_path, dict(
        status='COMPLETE', dataset=dataset, selection_lock_sha256=sha256(lock_path),
        predictions_sha256=sha256(prediction_path), inputs=data.inputs,
        acquisitions=len(data.parents), class_acquisitions=dict(Counter(p['class_id'] for p in data.parents)),
        physical_seconds=len(data.psd), grouped_folds=len(data.splits), mean_macro_f1=means,
        per_repetition=scores, choices=choices, paired_intervals=intervals,
        historical_uniform_check=dict(expected_percent=historical_uniform,
                                      reproduced_at_reported_precision=round(100 * means['full_uniform'], 2)
                                      == historical_uniform),
        historical_fold_file_available=False, historical_ig_predictions_available=False,
    ))
    log(dataset=dataset, stage='complete',
        macro_f1_percent={method: round(100 * value, 4) for method, value in means.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=CONFIGS)
    parser.add_argument('action', choices=('preflight', 'fit', 'evaluate'))
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        data = Inputs(args.dataset)
        if args.action == 'preflight':
            preflight(args.dataset, data)
        elif args.action == 'fit':
            fit(args.dataset, data, OUTPUT[args.dataset])
        else:
            evaluate(args.dataset, data, OUTPUT[args.dataset])


if __name__ == '__main__':
    main()
