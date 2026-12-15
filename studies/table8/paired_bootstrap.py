"""Paired class-stratified resampling over complete physical acquisitions."""
from collections import defaultdict
import numpy as np


def repeated_recording_interval(first, second, labels, acquisitions, draws=2000, seed=30621):
    labels = np.asarray(labels, dtype=int)
    acquisitions = np.asarray(acquisitions)
    if first.shape != second.shape or first.ndim != 3 or first.shape[1] != len(labels):
        raise ValueError("Aligned repetition, observation and class coordinates required")
    repeats, _, classes = first.shape
    identities = sorted(set(acquisitions))
    groups = defaultdict(list)
    masks = []
    for j, identity in enumerate(identities):
        mask = acquisitions == identity
        targets = np.unique(labels[mask])
        if len(targets) != 1:
            raise ValueError("An acquisition has inconsistent class labels")
        groups[int(targets[0])].append(j)
        masks.append(mask)
    rng = np.random.default_rng(seed)
    weights = np.zeros((draws, len(masks)))
    for ids in groups.values():
        weights[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), draws)
    values = []
    for prediction in (first,second):
        bank = np.zeros((len(masks),repeats,classes,classes))
        winners = prediction.argmax(axis=-1)
        for j,mask in enumerate(masks):
            for r, row in enumerate(winners):
                np.add.at(bank[j,r], (labels[mask], row[mask]), 1)
        bound = int(weights.sum(1).max()) * int(bank.sum((2,3)).max())
        if bound >= 2**52:
            raise ValueError("Counts exceed the exact float64 accumulation bound")
        confusion = np.einsum("ba,arij->brij",weights,bank,optimize=True)
        denom = confusion.sum(-1) + confusion.sum(-2)
        tp = np.diagonal(confusion,axis1=-2,axis2=-1)
        result = np.divide(2*tp,denom,out=np.zeros_like(tp),where=denom>0)
        values.append(result.mean(-1).mean(-1))
    quantiles=lambda x: np.quantile(x,[.025,.975]).tolist()
    return dict(draws=draws,seed=seed,repetitions=repeats,acquisitions=len(masks),
                difference_95pct=quantiles(values[0]-values[1]),first_mean_95pct=quantiles(values[0]),
                second_mean_95pct=quantiles(values[1]))
