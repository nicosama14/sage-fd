"""Replay adaptive, condition-transfer, spectral-shift, and runtime summaries."""

import numpy as np


def adaptive_scores(evidence):
    rows = []
    for dataset, tables in evidence["table_9"].items():
        repetitions = evidence["OOF_percent_by_seed"][dataset]
        if len(repetitions) * 3 != tables["total_folds"]:
            raise ValueError(f"{dataset}: adaptive replay has incomplete folds")
        for method, archived in tables["macro_f1"].items():
            score = float(np.mean([row[method] for row in repetitions.values()]))
            np.testing.assert_allclose(score, archived["macro_f1_percent"], atol=1e-10, rtol=0)
            rows.append(dict(dataset=dataset, method=method, folds=tables["total_folds"],
                             macro_f1_percent=score))
    return rows


def excluded_speed_scores(evidence):
    rows = []
    for method, record in evidence["excluded_speeds"].items():
        row = {"method": method}
        for speed, value in record["per_speed"].items():
            row[f"rpm_{speed}_percent"] = value
        row["pooled_percent"] = record["pooled_percent"]
        rows.append(row)
    return rows


def excluded_load_scores(evidence):
    rows = []
    for method, record in evidence["excluded_loads"].items():
        row = {"method": method}
        for load, value in record["per_load"].items():
            row[f"load_{load}Nm_percent"] = value
        row["pooled_percent"] = record["pooled_percent"]
        rows.append(row)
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
                [archived["unshifted_percent"], archived["minimum_percent"]],
                atol=1e-10, rtol=0,
            )
            rows.append(dict(method=method, selection_objective=objective,
                             unshifted_percent=nominal, minimum_percent=minimum))
    return rows


def runtime_scores(evidence):
    rows = []
    for method, metrics in evidence["measured_metrics"].items():
        latency = metrics["median_wall_ms"]
        rows.append(dict(method=method, folds=metrics["folds"],
                         coefficient_array_bytes=int(metrics["coefficient_array_bytes"]["median"]),
                         median_ms=latency["median"], minimum_ms=latency["minimum"],
                         maximum_ms=latency["maximum"],
                         median_workspace_KiB=metrics["median_workspace_KiB"]))
    return rows
