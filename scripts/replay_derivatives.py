"""Replay the regenerated adaptive and synthetic-shift summaries."""

import numpy as np


def adaptive_scores(evidence):
    rows = []
    for dataset, tables in evidence["table_9"].items():
        repetitions = evidence["OOF_percent_by_seed"][dataset]
        if len(repetitions) * 3 != tables["total_folds"]:
            raise ValueError(f"{dataset}: adaptive replay has incomplete folds")
        for method, archived in tables["macro_f1"].items():
            score = float(np.mean([row[method] for row in repetitions.values()]))
            np.testing.assert_allclose(score, archived["reconstructed_percent"], atol=1e-10, rtol=0)
            rows.append(dict(dataset=dataset, method=method, folds=tables["total_folds"],
                             reconstructed_percent=score, manuscript_percent=archived["manuscript_percent"]))
    return rows


def spectral_shift_scores(evidence):
    repetitions = evidence["OOF_percent_by_seed_and_shift"]
    deltas = [str(value) for value in evidence["shifts_bins"]]
    if len(repetitions) != 6 or len(deltas) != 5:
        raise ValueError("Synthetic-shift summary has incomplete repetitions or cases")
    rows = []
    for method, cases in evidence["table_12"].items():
        for objective, archived in cases.items():
            key = f"{objective}__{method}"
            nominal = float(np.mean([shifts["0"][key] for shifts in repetitions.values()]))
            minimum = float(np.mean([min(shifts[delta][key] for delta in deltas)
                                     for shifts in repetitions.values()]))
            np.testing.assert_allclose(
                [nominal, minimum],
                [archived["unshifted"]["reconstructed_percent"], archived["minimum"]["reconstructed_percent"]],
                atol=1e-10, rtol=0,
            )
            rows.append(dict(method=method, selection_objective=objective,
                             reconstructed_unshifted_percent=nominal, reconstructed_minimum_percent=minimum,
                             manuscript_unshifted_percent=archived["unshifted"]["manuscript_percent"],
                             manuscript_minimum_percent=archived["minimum"]["manuscript_percent"]))
    return rows


def runtime_scores(evidence):
    rows = []
    for method, metrics in evidence["measured_metrics"].items():
        reference = metrics["manuscript"]
        latency = metrics["median_wall_ms"]
        rows.append(dict(method=method, folds=metrics["folds"],
                         coefficient_array_bytes=int(metrics["coefficient_array_bytes"]["median"]),
                         measured_median_ms=latency["median"], measured_minimum_ms=latency["minimum"],
                         measured_maximum_ms=latency["maximum"],
                         manuscript_median_ms=reference["latency_ms"][0],
                         measured_workspace_KiB=metrics["regenerated_median_workspace_KiB"],
                         manuscript_workspace_KiB=reference["workspace_KiB"]))
    return rows
