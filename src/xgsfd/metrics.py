"""Physical-second metrics; acquisition weights for fitting and log loss."""
from collections import Counter
import numpy as np


def acquisition_weights(samples, require_train=True):
    if require_train and any(r['role'] != 'TRAIN' for r in samples):
        raise PermissionError('Fitting weights require TRAIN')
    count = Counter(r['acquisition_id'] for r in samples)
    parents = {r['acquisition_id']: r['class_id'] for r in samples}
    if any(parents[r['acquisition_id']] != r['class_id'] for r in samples):
        raise ValueError('Acquisition has conflicting labels')
    by_class = Counter(parents.values())
    weights = np.array([1/(count[r['acquisition_id']]*by_class[r['class_id']]) for r in samples])
    return weights / weights.mean()


def score(labels, probability):
    labels, probability = np.asarray(labels, dtype=int), np.asarray(probability, dtype=float)
    if probability.ndim != 2 or len(labels) != len(probability) or not np.isfinite(probability).all():
        raise ValueError('Invalid probabilities or label alignment')
    if not np.allclose(probability.sum(1), 1) or np.any(probability < 0):
        raise ValueError('Invalid probability simplex')
    predicted = probability.argmax(1)
    confusion = np.zeros((probability.shape[1], probability.shape[1]), dtype=int)
    np.add.at(confusion, (labels, predicted), 1)
    denominator = confusion.sum(0)+confusion.sum(1)
    f1 = np.divide(2*np.diag(confusion), denominator, out=np.zeros(len(denominator)), where=denominator > 0)
    return dict(macro_f1=float(f1.mean()), accuracy=float(np.mean(labels == predicted)),
                per_class_f1=f1.tolist(), confusion=confusion.tolist(), observations=len(labels))
