"""Targeted reconstruction of a frozen candidate; never writes official models."""
import warnings
from pathlib import Path
import numpy as np
from .data import Dataset
from .features import measurements
from .metrics import acquisition_weights, score
from .model import probabilities
from .regions import finite_cases
from .io import write_new


def feature_matrix(store, geometry, family):
    channels = [j for j, bounds in enumerate(geometry) if bounds]
    return np.stack([measurements(store.psd(i, channels), geometry, family) for i in range(len(store))])


def fit_candidate(root, dataset, candidate, output):
    """Explicit expensive command: TRAIN fit and VAL checks, without TEST access."""
    from sklearn.linear_model import LogisticRegression
    output = Path(output)
    if output.exists():
        raise FileExistsError('Use a new reconstruction output directory')
    train, validation = Dataset(root, dataset, 'TRAIN'), Dataset(root, dataset, 'VAL')
    local = candidate.get('template') in ('L2', 'L4') and candidate['family'] == 'spectral5'
    cases = finite_cases(candidate['channel_intervals'], train.settings['frequency_bins'], local)
    # Case-major order matches the preserved robust fitting objective.
    x = np.concatenate([feature_matrix(train, c['channel_intervals'], candidate['family']) for c in cases])
    mean, raw_std = x.mean(0), x.std(0)
    std = np.where(raw_std < 1e-6, 1., raw_std)
    weights = np.tile(acquisition_weights(train.samples)/len(cases), len(cases))
    labels = np.tile([r['class_id'] for r in train.samples], len(cases))
    assert np.isclose(weights.sum(), len(train))
    model = LogisticRegression(C=candidate['C'], solver='lbfgs', max_iter=2000, tol=1e-5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit((x-mean)/std, labels, sample_weight=weights)
    if caught or np.any(model.n_iter_ >= 2000):
        raise RuntimeError('Fit did not converge cleanly')
    val_labels = [r['class_id'] for r in validation.samples]
    results = []
    for case in cases:
        features = feature_matrix(validation, case['channel_intervals'], candidate['family'])
        probability = probabilities(((features-mean)/std) @ model.coef_.T + model.intercept_)
        results.append(dict(name=case['name'], **score(val_labels, probability)))
    beta = model.coef_/std
    equation = dict(dataset=dataset, family=candidate['family'],
                    channel_intervals=candidate['channel_intervals'], classes=train.settings['labels'],
                    beta=beta.tolist(), intercept=(model.intercept_-beta@mean).tolist(),
                    TRAIN_reference=mean.tolist(), requires_CNN=False, requires_true_label=False)
    output.mkdir(parents=True)
    write_new(output/'equation.json', equation)
    write_new(output/'validation.json', dict(candidate=candidate['id'], cases=results,
              VAL=results[0]['macro_f1'], VAL_worst=min(r['macro_f1'] for r in results),
              training_views=len(cases), TEST_accessed=False, automatic_promotion=False))
    return results
