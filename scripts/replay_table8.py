"""Recover repeated OOF scores from the frozen winning class indices."""
from collections import defaultdict
import csv

import numpy as np


METHODS = (
    ("MD-CF", 1, 10, "full_uniform", "log_spaced"),
    ("KAIST", 4, 40, "full_uniform", "log_spaced"),
    ("MAFAULDA", 2, 20, "full_uniform_2ch", "log_spaced_2ch"),
    ("MAFAULDA", 6, 60, "full_uniform", "log_spaced"),
)


def f1(confusion):
    denom = confusion.sum(-1) + confusion.sum(-2)
    tp = np.diagonal(confusion, axis1=-2, axis2=-1)
    return np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)


def table8(evidence, expected):
    """Return one row per paper comparison and the accompanying checks."""
    rows, details = [], {}
    for dataset, record in expected.items():
        with (evidence / "splits" / f"{dataset.lower()}.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            acquisitions = list(csv.DictReader(stream))
        with np.load(evidence / "table8" / f"{dataset.lower()}.npz", allow_pickle=False) as archive:
            ids, labels, seeds = (archive[k] for k in ("acquisition_index", "labels", "repetition_seeds"))
            predictions = {method: archive[method] for method in record["scores"]}
        fold_ids = verify_acquisitions(acquisitions, ids, labels, seeds)
        if {row["fold"] for row in record["l1_choices"]} != fold_ids or len(record["l1_choices"]) != len(fold_ids):
            raise ValueError(f"{dataset}: L1 choices do not cover the recorded folds")

        class_count = int(labels.max()) + 1
        banks, scores = {}, {}
        for method, predicted in predictions.items():
            if predicted.shape != (len(seeds), len(labels)) or predicted.max() >= class_count:
                raise ValueError(f"{dataset}/{method}: invalid prediction labels")
            bank = np.zeros((len(acquisitions), len(seeds), class_count, class_count), dtype=np.int64)
            for repeat, classes in enumerate(predicted):
                np.add.at(bank[:, repeat], (ids, labels, classes), 1)
            banks[method] = bank
            per_class = f1(bank.sum(0))
            scores[method] = dict(macro_f1=float(per_class.mean(-1).mean()),
                                  per_repetition=per_class.mean(-1).tolist(),
                                  per_class=per_class.mean(0).tolist())
            np.testing.assert_allclose(scores[method]["macro_f1"], record["scores"][method],
                                       atol=1e-12, rtol=0, err_msg=f"{dataset}/{method}")

        intervals = {}
        for contrast, frozen in record["intervals"].items():
            first, second = contrast.split("_minus_")
            weights = acquisition_bootstrap(acquisitions, frozen["seed"], frozen["draws"])
            difference = bootstrap_f1(weights, banks[first]) - bootstrap_f1(weights, banks[second])
            interval = np.quantile(difference, [0.025, 0.975])
            np.testing.assert_allclose(interval, frozen["difference_95pct"], atol=1e-12, rtol=0,
                                       err_msg=f"{dataset}/{contrast}")
            intervals[contrast] = (100 * interval).tolist()

        median = float(np.median([row["active_bins"] for row in record["l1_choices"]]))
        boundary = sum(row["lambda_fraction"] == record["l1_min_grid_fraction"] for row in record["l1_choices"])
        if median != record["l1_active_bins_median"] or boundary != record["l1_boundary_fold_count"]:
            raise ValueError(f"{dataset}: L1 selection summary changed")
        details[dataset] = dict(acquisitions=len(acquisitions), seconds=len(labels), folds=len(fold_ids),
                                repetitions=len(seeds), scores=scores, paired_interval_percentage_points=intervals,
                                l1_active_bins_median=median, l1_boundary_fold_count=boundary)

    for dataset, channels, dimension, uniform, log in METHODS:
        d = details[dataset]
        show_l1 = (dataset, channels) != ("MAFAULDA", 2)
        rows.append(dict(dataset=dataset, channels=channels, measurements=dimension,
                         uniform_macro_f1_percent=100*d["scores"][uniform]["macro_f1"],
                         log_spaced_macro_f1_percent=100*d["scores"][log]["macro_f1"],
                         l1_macro_f1_percent=100*d["scores"]["full_psd_l1"]["macro_f1"] if show_l1 else None,
                         l1_active_bins_median=d["l1_active_bins_median"] if show_l1 else None))
    return rows, details


def verify_acquisitions(acquisitions, ids, labels, seeds):
    if (len(ids) != len(labels) or ids.min() < 0 or ids.max() >= len(acquisitions)
            or len({row["acquisition_id"] for row in acquisitions}) != len(acquisitions)
            or len(set(seeds.tolist())) != 6):
        raise ValueError("Invalid acquisition indices, identities or repetition seeds")
    class_ids = np.array([int(row["class_id"]) for row in acquisitions])
    if not np.array_equal(class_ids[ids], labels):
        raise ValueError("An acquisition has inconsistent class labels")
    if np.bincount(ids, minlength=len(acquisitions)).tolist() != [int(row["seconds"]) for row in acquisitions]:
        raise ValueError("The observation list does not match the acquisition lengths")

    fold_ids = {f"repeat{seed}_fold{fold}" for seed in seeds for fold in range(3)}
    if {key for key in acquisitions[0] if key.startswith("repeat")} != fold_ids:
        raise ValueError("Unexpected folded assignment columns")
    roles = {"TRAIN", "VAL", "TEST"}
    for name in fold_ids:
        if {row[name] for row in acquisitions} != roles:
            raise ValueError(f"{name}: missing role or unexpected value")
    for seed in seeds:
        names = [f"repeat{seed}_fold{fold}" for fold in range(3)]
        if any(sum(row[name] == "TEST" for name in names) != 1 for row in acquisitions):
            raise ValueError(f"{seed}: out-of-fold predictions require exactly one test role per acquisition")
    return fold_ids


def acquisition_bootstrap(acquisitions, seed, draws):
    """Match the source RNG order and share each draw across fitted repetitions."""
    groups = defaultdict(list)
    order = sorted(range(len(acquisitions)), key=lambda i: acquisitions[i]["acquisition_id"])
    for i in order:
        groups[int(acquisitions[i]["class_id"])].append(i)

    rng = np.random.default_rng(seed)
    # The small integer counts and their sums are exact in float64.
    weights = np.zeros((draws, len(acquisitions)))
    for indices in groups.values():
        count = len(indices)
        weights[:, indices] = rng.multinomial(count, np.full(count, 1/count), draws)
    return weights


def bootstrap_f1(weights, bank):
    max_total_count = int(weights.sum(1).max()) * int(bank.sum((2, 3)).max())
    if max_total_count >= 2**52:
        raise ValueError("Counts exceed exact float64 accumulation bound")
    confusions = np.einsum("ba,arij->brij", weights, bank.astype(np.float64), optimize=True)
    return f1(confusions).mean(-1).mean(-1)
