"""Extend the full-spectrum L1 validation grid without altering the original runs."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

import additional_baselines as additional
import kaist_baselines as core
from paired_bootstrap import repeated_recording_interval

np = core.np
NAME = 'full_psd_l1'
EXTRA = (1 / 32, 1 / 64, 1 / 128)
DATASETS = ('KAIST', 'MD-CF', 'MAFAULDA')
HOME = ROOT / 'outputs/table8/l1-initial-extension'


def load(dataset):
    prior = core.OUTPUT if dataset == 'KAIST' else additional.OUTPUT[dataset]
    data = core.Prepared(prior) if dataset == 'KAIST' else additional.Inputs(dataset)
    lock = core.read(prior / 'selection_lock.json')
    selections = lock['selection_files'] if dataset == 'KAIST' else lock['selections']
    prior_summary = core.read(prior / 'summary.json')
    baseline_hash = core.sha256(prior / 'predictions.npz')
    if (baseline_hash != prior_summary['predictions_sha256']
            or core.sha256(prior / 'selection_lock.json') != prior_summary['selection_lock_sha256']
            or (dataset == 'KAIST' and lock['code_sha256'] != core.sha256(core.__file__))
            or (dataset != 'KAIST' and data.inputs != lock['inputs'])):
        raise ValueError(f'Incompatible original artifacts: {dataset}')
    identity = dict(dataset=dataset, code_sha256=core.sha256(__file__),
                    candidate_alpha_fractions=list(core.L1_FRACTIONS + EXTRA),
                    baseline_lock_sha256=prior_summary['selection_lock_sha256'],
                    baseline_predictions_sha256=baseline_hash,
                    cache_sha256=data.report['cache_sha256'], splits_sha256=data.report['splits_sha256'])
    return data, prior, selections, identity


def fit_fold(data, fold, prior, selections):
    root = prior / 'fits' / fold['id']
    path = root / 'selection.json'
    selected = core.read(path)
    if (core.sha256(path) != selections[fold['id']]
            or core.sha256(root / 'models.npz') != selected['models_sha256']):
        raise ValueError('Prior selection identity mismatch')
    original = selected['choices'][NAME]
    with np.load(root / 'models.npz', allow_pickle=False) as f:
        w, b, mean, std = [f[f'{NAME}__{key}'] for key in ('coef', 'intercept', 'mean', 'std')]
    train, y, samples = data.role(fold, 'TRAIN')
    val, labels, val_samples = data.role(fold, 'VAL')
    x = core.log_spectrum(data.psd[train])
    x -= mean
    x /= std
    validation = core.log_spectrum(data.psd[val])
    validation -= mean
    validation /= std
    alpha_max = original['alpha'] / original['alpha_fraction']
    weights = core.acquisition_weights(samples)
    targets = np.eye(data.classes)[y]
    model = (w, b)
    options = [original]
    models = [model]
    for fraction in EXTRA:
        alpha = alpha_max * fraction
        w, b, check = core.sparse_solution(x, targets, weights, alpha, model)
        model = (w, b)
        active = np.flatnonzero(np.any(w != 0, axis=0))
        p = core.probabilities(validation[:, active] @ w[:, active].T + b)
        options.append(dict(id=NAME, recipe='N0A0', alpha=alpha, alpha_fraction=fraction,
                            C=1 / (len(x) * alpha), dimension=len(active),
                            VAL=core.score(labels, p)['macro_f1'],
                            VAL_nominal_logloss=core.balanced_loss(labels, p, val_samples), **check))
        models.append(model)
    choice = core.nominal_select(options)
    i = next(i for i, option in enumerate(options) if option is choice)
    w, b = models[i]
    return dict(choices={NAME: choice}, candidates=options), dict(coef=w, intercept=b, mean=mean, std=std)


def fit(dataset):
    data, prior, selections, identity = load(dataset)
    out = HOME / dataset
    lock_path = out / 'selection_lock.json'
    if lock_path.exists():
        raise FileExistsError(lock_path)
    checked = {}
    for fold in data.splits:
        directory = out / fold['id']
        record = directory / 'selection.json'
        equation = directory / 'model.npz'
        if record.exists():
            audit = core.read(record)
            if audit['identity'] != identity or audit['model_sha256'] != core.sha256(equation):
                raise ValueError(f'Incompatible unfinished selection {fold["id"]}')
        else:
            directory.mkdir(parents=True, exist_ok=True)
            audit, model = fit_fold(data, fold, prior, selections)
            core.write_npz(equation, model)
            audit.update(identity=identity, model_sha256=core.sha256(equation))
            core.save(record, audit)
        checked[fold['id']] = core.sha256(record)
        result = audit['choices'][NAME]
        core.log(dataset=dataset, stage='validation_selection', fold=fold['id'],
                 alpha_fraction=result['alpha_fraction'], active_bins=result['dimension'])
    core.save(lock_path, dict(status='ALL_SELECTIONS_FROZEN_BEFORE_TEST', identity=identity,
                              heldout_used=False, selections=checked))


def evaluate():
    # Verify the complete longitudinal selection bank before reading any held-out predictions.
    loaded = {dataset: load(dataset) for dataset in DATASETS}
    for dataset, (data, _, _, identity) in loaded.items():
        lock = core.read(HOME / dataset / 'selection_lock.json')
        if (lock['status'] != 'ALL_SELECTIONS_FROZEN_BEFORE_TEST' or lock['heldout_used']
                or lock['identity'] != identity or set(lock['selections']) != {f['id'] for f in data.splits}):
            raise ValueError(f'Missing or incompatible selection lock: {dataset}')
    for dataset, (data, prior, _, identity) in loaded.items():
        out = HOME / dataset
        if (out / 'summary.json').exists():
            raise FileExistsError(out / 'summary.json')
        lock = core.read(out / 'selection_lock.json')
        with np.load(prior / 'predictions.npz', allow_pickle=False) as old:
            seeds, labels, acquisitions = (old[key] for key in ('repetition_seeds', 'labels', 'acquisitions'))
            previous = old[NAME]
            uniform = old['full_uniform_2ch' if dataset == 'MAFAULDA' else 'full_uniform']
        visited = np.zeros(previous.shape[:2], dtype=bool)
        predictions = np.empty_like(previous)
        rep_lookup = {seed: i for i, seed in enumerate(seeds)}
        dimensions = []
        fractions = []
        for fold in data.splits:
            directory = out / fold['id']
            record, equation = directory / 'selection.json', directory / 'model.npz'
            audit = core.read(record)
            if (core.sha256(record) != lock['selections'][fold['id']]
                    or core.sha256(equation) != audit['model_sha256']):
                raise ValueError('Frozen artifact changed')
            winner = audit['choices'][NAME]
            fractions.append(winner['alpha_fraction'])
            dimensions.append(winner['dimension'])
            indices, y, records = data.role(fold, 'TEST')
            r = rep_lookup[fold['seed']]
            if (visited[r, indices].any() or not np.array_equal(y, labels[indices])
                    or list(acquisitions[indices]) != [item['acquisition_id'] for item in records]):
                raise ValueError('Invalid reconstruction of original prediction order')
            visited[r, indices] = True
            with np.load(equation, allow_pickle=False) as f:
                w, b, mean, std = (f[key] for key in ('coef', 'intercept', 'mean', 'std'))
            active = np.flatnonzero(np.any(w != 0, axis=0))
            x = core.log_spectrum(data.psd[indices])[:, active]
            predictions[r, indices] = core.probabilities(((x - mean[active]) / std[active]) @ w[:, active].T + b)
        if not visited.all() or not np.allclose(predictions.sum(axis=-1), 1):
            raise ValueError('Incomplete predictions')
        pairs = {key: repeated_recording_interval(predictions, other, labels, acquisitions,
                                                   draws=2000, seed=40117)
                 for key, other in [('original_l1', previous), ('uniform', uniform)]}
        scores = [core.score(labels, p)['macro_f1'] for p in predictions]
        predictions_path = out / 'predictions.npz'
        core.write_npz(predictions_path, dict(probabilities=predictions, labels=labels,
                                               acquisitions=acquisitions, repetition_seeds=seeds))
        summary = dict(identity=identity, macro_f1_percent=100 * float(np.mean(scores)),
                       active_bins_by_fold=dimensions, selected_alpha_fractions=fractions,
                       selection_lock_sha256=core.sha256(out / 'selection_lock.json'),
                       predictions_sha256=core.sha256(predictions_path), paired_intervals=pairs)
        core.save(out / 'summary.json', summary)
        core.log(dataset=dataset, stage='complete', macro_f1_percent=summary['macro_f1_percent'],
                 bins=[min(dimensions), float(np.median(dimensions)), max(dimensions)],
                 alpha_fractions=dict(Counter(fractions)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('fit', 'evaluate'))
    p.add_argument('dataset', choices=DATASETS, nargs='?')
    args = p.parse_args()
    with core.threadpool_limits(limits=4):
        if args.action == 'fit':
            fit(args.dataset)
        else:
            evaluate()
