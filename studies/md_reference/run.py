"""Refit the fixed MD-CF P4 models on the recovered reference TRAIN cohort."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / sub) for sub in ("src", "studies/table8", "studies/cwru")]

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from common import read, save, sha256
from kaist_baselines import Prepared
from xgsfd.features import mean_features
from xgsfd.metrics import acquisition_weights, score
from xgsfd.model import contrast, probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-md-cf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    prepared = Prepared(args.prepared_md_cf.resolve(strict=True))
    evidence = ROOT / "evidence/md-reference"
    contract = read(evidence / "training_contract.json")
    comparison = read(evidence / "p4-refit-summary.json")
    roles = comparison["roles"]
    if (prepared.report["dataset"] != "MD-CF"
            or prepared.report["data_manifest_sha256"] != sha256(ROOT / "manifests/data.json")
            or set(roles) != {p["acquisition_id"] for p in prepared.parents}
            or set(contract["TRAIN"]) != {key for key, role in roles.items() if role == "TRAIN"}
            or len(prepared.psd) != 5280):
        raise ValueError("The prepared recordings differ from the reference cohort")

    parents = sorted(prepared.parents, key=lambda p: p["acquisition_id"])
    samples = [
        dict(role=roles[row["acquisition_id"]], acquisition_id=row["acquisition_id"],
             class_id=row["class_id"], second=i - row["start"])
        for row in parents for i in range(row["start"], row["stop"])
    ]
    order = [i for row in parents for i in range(row["start"], row["stop"])]
    if sorted(order) != list(range(len(prepared.psd))):
        raise ValueError("Physical seconds do not partition the prepared data")
    indices = {role: np.flatnonzero([sample["role"] == role for sample in samples])
               for role in ("TRAIN", "VAL", "TEST")}
    train = indices["TRAIN"]
    if len(train) != contract["count"]:
        raise ValueError("Reference TRAIN support changed")
    labels = np.asarray([sample["class_id"] for sample in samples])
    weights = acquisition_weights([samples[i] for i in train])
    spectrum = prepared.psd[order, 0]
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    with threadpool_limits(limits=4):
        for family, reference in comparison["results"].items():
            geometry = contract["geometry"]
            features = mean_features(spectrum, geometry[0], family).reshape(len(spectrum), -1).astype(np.float64)
            train_features = features[train]
            mean, std = train_features.mean(0), train_features.std(0)
            std = np.where(std < 1e-6, 1.0, std)
            model = LogisticRegression(C=reference["C"], solver="lbfgs", max_iter=2000, tol=1e-5)
            model.fit((train_features - mean) / std, labels[train], sample_weight=weights)
            if model.n_iter_.max() >= model.max_iter:
                raise RuntimeError("Reference logistic refit did not converge")
            beta = model.coef_ / std
            intercept = model.intercept_ - beta @ mean
            equation = dict(dataset="MD-CF", family=family, channel_intervals=geometry,
                            classes=prepared.settings["labels"], beta=beta.tolist(),
                            intercept=intercept.tolist(), TRAIN_reference=mean.tolist())
            save(args.output / f"{family}-equation.json", equation)
            p = probabilities(features @ beta.T + intercept)
            percent = []
            for role in ("VAL", "TEST"):
                rows = indices[role]
                metrics = score(labels[rows], p[rows])
                np.testing.assert_array_equal(metrics["confusion"], reference[f"{role}_confusion"])
                percent.append(100 * metrics["macro_f1"])
            np.testing.assert_allclose(percent, reference["reproduced_percent"], atol=1e-10, rtol=0)
            results[family] = dict(reproduced_percent=percent,
                                   scores_used_to_infer_roles=reference["scores_used_to_infer_roles"])
            print(family, [round(value, 4) for value in percent])
            if family == contract["family"]:
                audits = {}
                for case, row in read(evidence / "audits.json").items():
                    identity, second = case.rsplit("|second=", 1)
                    index = next(i for i, sample in enumerate(samples)
                                 if sample["acquisition_id"] == identity and sample["second"] == int(second))
                    expected = row["outcome"]
                    actual = contrast(features[index], equation, expected["predicted_or_selected_class"],
                                      expected["rival_class"])
                    for key in ("log_odds", "contributions"):
                        np.testing.assert_allclose(actual[key], expected[key], atol=1e-8, rtol=1e-8)
                    audits[case] = actual
                save(args.output / "audits.json", audits)
    save(args.output / "summary.json", dict(status=comparison["status"], results=results))


if __name__ == "__main__":
    main()
