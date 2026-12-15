"""Explicit multinomial inference and exact class-contrast contributions."""
import numpy as np
from .features import measurements


def probabilities(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite scores')
    value = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return value / value.sum(axis=-1, keepdims=True)


def predict(psd_by_channel, equation):
    phi = measurements(psd_by_channel, equation['channel_intervals'], equation['family'])
    scores = np.asarray(equation['beta']) @ phi + np.asarray(equation['intercept'])
    return phi, scores, probabilities(scores)


def contrast(phi, equation, k=None, r=None):
    phi = np.asarray(phi, dtype=np.float64)
    beta, bias = np.asarray(equation['beta']), np.asarray(equation['intercept'])
    scores = beta @ phi + bias
    order = np.argsort(-scores, kind='stable')
    k = int(order[0]) if k is None else int(k)
    r = int(order[1]) if r is None else int(r)
    if k == r or min(k, r) < 0 or max(k, r) >= len(scores):
        raise ValueError('Expected two distinct valid class indices')
    reference = np.asarray(equation['TRAIN_reference'])
    delta = beta[k] - beta[r]
    terms = delta * (phi-reference)
    base = float(bias[k]-bias[r] + delta @ reference)
    return dict(predicted_or_selected_class=k, rival_class=r, base=base,
                contributions=terms.tolist(), log_odds=float(scores[k]-scores[r]),
                reconstructed=float(base+terms.sum()))
