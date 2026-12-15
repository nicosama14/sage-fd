"""Extend the L1 validation grid on the reconstructed grouped folds."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import l1_sensitivity as prior_grid

core, np = prior_grid.core, prior_grid.np
OUT = Path(__file__).resolve().parent / 'l1_grid'
EXTRA = tuple(2.0 ** -power for power in range(8, 13))


def inputs(dataset):
    data, baseline, _, source_id = prior_grid.load(dataset)
    path = prior_grid.HOME / dataset
    summary = core.read(path / 'summary.json')
    lock_sha = core.sha256(path / 'selection_lock.json')
    lock = core.read(path / 'selection_lock.json')
    if (lock['identity'] != source_id or summary['identity'] != source_id
            or lock['status'] != 'ALL_SELECTIONS_FROZEN_BEFORE_TEST' or lock['heldout_used']
            or summary['selection_lock_sha256'] != lock_sha
            or set(lock['selections']) != {fold['id'] for fold in data.splits}):
        raise ValueError(f'{dataset}: invalid initial-extension selection lock')
    identity = dict(dataset=dataset, code_sha256=core.sha256(__file__),
                    prior_lock_sha256=lock_sha, prior_summary_sha256=core.sha256(path / 'summary.json'),
                    grid=source_id['candidate_alpha_fractions'] + list(EXTRA))
    return data, baseline, lock, summary, identity


def verified_fold(directory, selection_sha):
    record = directory / 'selection.json'
    if core.sha256(record) != selection_sha:
        raise ValueError(f'Invalid selection checksum: {record}')
    result = core.read(record)
    if core.sha256(directory / 'model.npz') != result['model_sha256']:
        raise ValueError(f'Invalid model checksum: {directory}')
    return result


def fit(data, fold, original, source):
    name = prior_grid.NAME
    first = original['choices'][name]
    with np.load(source / 'model.npz', allow_pickle=False) as model:
        w, b, mean, std = (model[key] for key in ('coef', 'intercept', 'mean', 'std'))
    train, train_labels, train_samples = data.role(fold, 'TRAIN')
    val, val_labels, val_samples = data.role(fold, 'VAL')
    x = core.log_spectrum(data.psd[train])
    x -= mean
    x /= std
    validation = core.log_spectrum(data.psd[val])
    validation -= mean
    validation /= std
    targets = np.eye(data.classes)[train_labels]
    weights = core.acquisition_weights(train_samples)
    alpha_max = first['alpha'] / first['alpha_fraction']
    candidates, models = [first], [(w, b)]
    for fraction in EXTRA:
        alpha = alpha_max * fraction
        w, b, check = core.sparse_solution(x, targets, weights, alpha, (w, b))
        active = np.flatnonzero(np.any(w != 0, axis=0))
        probabilities = core.probabilities(validation[:, active] @ w[:, active].T + b)
        candidates.append(dict(id=name, recipe='N0A0', alpha=alpha, alpha_fraction=fraction,
                               C=1 / (len(x) * alpha), dimension=len(active),
                               VAL=core.score(val_labels, probabilities)['macro_f1'],
                               VAL_nominal_logloss=core.balanced_loss(val_labels, probabilities, val_samples),
                               **check))
        models.append((w, b))
    choice = core.nominal_select(candidates)
    w, b = next(model for row, model in zip(candidates, models) if row is choice)
    return dict(choice=choice, candidates=candidates), dict(coef=w, intercept=b, mean=mean, std=std)


def freeze(dataset):
    data, _, prior_lock, _, identity = inputs(dataset)
    directory = OUT / dataset
    lock_path = directory / 'selection_lock.json'
    if lock_path.exists():
        raise FileExistsError(lock_path)
    selections = {}
    for fold in data.splits:
        fold_id = fold['id']
        original_path = prior_grid.HOME / dataset / fold_id
        original = verified_fold(original_path, prior_lock['selections'][fold_id])
        target = directory / fold_id
        record, model = target / 'selection.json', target / 'model.npz'
        if record.exists():
            result = verified_fold(target, core.sha256(record))
            if result['identity'] != identity or core.nominal_select(result['candidates']) != result['choice']:
                raise ValueError(f'Incompatible partial run: {target}')
        else:
            result, arrays = fit(data, fold, original, original_path)
            target.mkdir(parents=True, exist_ok=True)
            core.write_npz(model, arrays)
            core.save(record, {**result, 'identity': identity, 'model_sha256': core.sha256(model)})
        selections[fold_id] = core.sha256(record)
        winner = result['choice']
        core.log(dataset=dataset, fold=fold_id, fraction=winner['alpha_fraction'],
                 val_macro_f1=winner['VAL'], active_bins=winner['dimension'])
    core.save(lock_path, dict(status='ALL_SELECTIONS_FROZEN_BEFORE_TEST', heldout_used=False,
                              identity=identity, selections=selections))


def evaluate():
    validated = {}
    for dataset in prior_grid.DATASETS:
        data, baseline, _, prior_summary, identity = inputs(dataset)
        directory = OUT / dataset
        lock = core.read(directory / 'selection_lock.json')
        if (lock['status'] != 'ALL_SELECTIONS_FROZEN_BEFORE_TEST' or lock['heldout_used']
                or lock['identity'] != identity or set(lock['selections']) != {fold['id'] for fold in data.splits}):
            raise ValueError(f'Missing selection lock: {dataset}')
        choices = [verified_fold(directory / f['id'], lock['selections'][f['id']]) for f in data.splits]
        if any(core.nominal_select(r['candidates']) != r['choice']
               or [c['alpha_fraction'] for c in r['candidates'][1:]] != list(EXTRA)
               or any(c['kkt_max'] > c['tolerance'] for c in r['candidates'][1:]) for r in choices):
            raise ValueError(f'Invalid candidates in {dataset}')
        validated[dataset] = (data, baseline, prior_summary, identity, choices)

    for dataset, (data, baseline, prior_summary, identity, choices) in validated.items():
        directory = OUT / dataset
        prior_path = prior_grid.HOME / dataset / 'predictions.npz'
        if (directory / 'summary.json').exists() or core.sha256(prior_path) != prior_summary['predictions_sha256']:
            raise ValueError(f'Existing evaluation or invalid initial-extension predictions: {dataset}')
        with np.load(prior_path, allow_pickle=False) as prior:
            seeds, labels, ids, previous = (prior[k] for k in ('repetition_seeds', 'labels', 'acquisitions', 'probabilities'))
        uniform_key = 'full_uniform_2ch' if dataset == 'MAFAULDA' else 'full_uniform'
        with np.load(baseline / 'predictions.npz', allow_pickle=False) as controls:
            if any(not np.array_equal(controls[k], a) for k, a in (
                    ('repetition_seeds', seeds), ('labels', labels), ('acquisitions', ids))):
                raise ValueError(f'Invalid alignment of baseline groups: {dataset}')
            uniform = controls[uniform_key]
        predictions, seen = np.empty_like(previous), np.zeros(previous.shape[:2], dtype=bool)
        row_by_seed = {seed: i for i, seed in enumerate(seeds)}
        for fold, record in zip(data.splits, choices):
            test, test_labels, samples = data.role(fold, 'TEST')
            row = row_by_seed[fold['seed']]
            if (seen[row, test].any() or not np.array_equal(test_labels, labels[test])
                    or list(ids[test]) != [s['acquisition_id'] for s in samples]):
                raise ValueError(f'Invalid assignment of test acquisitions: {fold["id"]}')
            with np.load(directory / fold['id'] / 'model.npz', allow_pickle=False) as model:
                w, b, mean, std = (model[k] for k in ('coef', 'intercept', 'mean', 'std'))
            active = np.flatnonzero(np.any(w != 0, axis=0))
            x = core.log_spectrum(data.psd[test])[:, active]
            p = core.probabilities(((x - mean[active]) / std[active]) @ w[:, active].T + b)
            if record['choice'] == record['candidates'][0] and not np.allclose(p, previous[row, test], atol=1e-12, rtol=1e-10):
                raise ValueError(f'Unchanged model produced different probabilities: {fold["id"]}')
            predictions[row, test], seen[row, test] = p, True
        if not seen.all() or not np.allclose(predictions.sum(axis=-1), 1):
            raise ValueError(f'Incomplete or invalid predictions: {dataset}')
        pairs = {name: prior_grid.repeated_recording_interval(predictions, other, labels, ids, draws=2000, seed=40117)
                 for name, other in [('prior_l1', previous), ('uniform', uniform)]}
        score = 100 * float(np.mean([core.score(labels, p)['macro_f1'] for p in predictions]))
        winners = [r['choice'] for r in choices]
        fractions = Counter(w['alpha_fraction'] for w in winners)
        bins = [w['dimension'] for w in winners]
        path = directory / 'predictions.npz'
        core.write_npz(path, dict(probabilities=predictions, labels=labels, acquisitions=ids, repetition_seeds=seeds))
        core.save(directory / 'summary.json', dict(identity=identity, grouped_folds=len(winners),
                  prior_boundary_folds=prior_summary['selected_alpha_fractions'].count(1 / 128),
                  new_boundary_folds=fractions[EXTRA[-1]], lambda_fractions=dict(fractions),
                  expanded_grid_selected_folds=sum(fractions[f] for f in EXTRA),
                  macro_f1_percent=score, prior_macro_f1_percent=prior_summary['macro_f1_percent'],
                  active_bins=[min(bins), float(np.median(bins)), max(bins)], paired_intervals=pairs,
                  selection_lock_sha256=core.sha256(directory / 'selection_lock.json'),
                  predictions_sha256=core.sha256(path)))
        core.log(dataset=dataset, macro_f1_percent=score, selected_fractions=dict(fractions))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=(*prior_grid.DATASETS, 'evaluate'))
    args = parser.parse_args()
    with core.threadpool_limits(limits=4):
        if args.dataset == 'evaluate':
            evaluate()
        else:
            freeze(args.dataset)
