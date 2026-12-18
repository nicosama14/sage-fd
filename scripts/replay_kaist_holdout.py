"""Recompute KAIST boundary-perturbation curves and the worked physical audit."""
import numpy as np

from replay_table8 import f1
from xgsfd.io import read
from xgsfd.model import contrast


def replay_kaist_holdout(evidence, expected):
    choices = ("N0A0", "N1A0", "N0A1", "N1A1", "wrapper")
    result = []
    with np.load(evidence / "reference-holdout/results/kaist_factorial_predictions.npz", allow_pickle=False) as z:
        targets = z["labels"]
        if len(targets) != 600 or len(set(z["sample_ids"])) != 600:
            raise ValueError("The KAIST reference TEST set has 600 physical seconds")
        for mode in choices:
            values = []
            predictions = z[mode]
            if predictions.shape != (13, len(targets)):
                raise ValueError("The boundary analysis requires 13 evaluation views")
            for classes in predictions:
                confusion = np.zeros((5, 5), dtype=int)
                np.add.at(confusion, (targets, classes), 1)
                values.append(float(f1(confusion).mean()))
            np.testing.assert_allclose(values, [v["macro_f1"] for v in expected[mode]["curves"]], atol=1e-12, rtol=0)
            result.append(dict(fitting_recipe=mode, nominal_test_macro_f1_percent=100 * values[0],
                               worst_case_test_macro_f1_percent=100 * min(values)))
    return result


def physical_case(evidence):
    ref = evidence / "reference-holdout"
    worked = read(ref / "results/table17_physical.json")
    equation = read(ref / "models/KAIST/equation.json")
    settings = read(ref / "models/KAIST/settings.json")
    interp = read(ref / "results/interpretation.json")["datasets"]["KAIST"]["cases"]
    match = next(c for c in interp if c["sample_id"] == worked["sample_id"])
    labels = settings["labels"]
    cls_a = labels.index(worked["predicted_class"])
    cls_b = labels.index(worked["rival_class"])
    result = contrast(match["measurements"], equation, cls_a, cls_b)
    np.testing.assert_allclose(result["log_odds"], result["reconstructed"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(result["log_odds"], worked["net_log_odds"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(result["base"], worked["base_log_odds"], atol=1e-12, rtol=0)
    rows = []
    for term in worked["terms"]:
        idx = term["index"]
        np.testing.assert_allclose(match["measurements"][idx], term["measured"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(equation["TRAIN_reference"][idx], term["reference"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(result["contributions"][idx], term["contribution"], atol=1e-12, rtol=0)
        rows.append(dict(descriptor=term["descriptor"], measured=term["measured"],
                         training_reference=term["reference"], contribution=term["contribution"]))
    np.testing.assert_allclose(sum(r["contribution"] for r in rows), worked["band_sum_log_odds"], atol=1e-12, rtol=0)
    return rows
