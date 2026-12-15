"""Verify the paper artifact and regenerate its self-contained outputs."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xgsfd.io import contained, read, sha256


def verify():
    sealed = read(ROOT / "manifests/release-integrity.json")
    for name, digest in sealed.items():
        file = contained(ROOT, name)
        if sha256(file) != digest:
            raise ValueError(f"Release artifact differs from its SHA-256: {name}")
    return len(sealed)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def holdout_summary():
    from replay_table8 import f1
    import numpy as np

    rows = []
    for dataset, source in read(ROOT / "manifests/selection.json")["datasets"].items():
        expected = source["TEST"]
        confusion = np.array(expected["confusion"])
        macro_f1 = float(f1(confusion).mean())
        accuracy = float(confusion.trace() / confusion.sum())
        np.testing.assert_allclose([macro_f1, accuracy], [expected["macro_f1"], expected["accuracy"]],
                                   atol=1e-12, rtol=0)
        rows.append(dict(dataset=dataset, model=source["id"], macro_f1_percent=100*macro_f1,
                         accuracy_percent=100*accuracy, observations=int(confusion.sum())))
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "tables", "figures", "all"))
    parser.add_argument("--output", type=Path, help="New destination for generated results")
    args = parser.parse_args()
    verified = verify()
    if args.stage == "verify":
        print(f"Verified {verified} files")
        return
    if args.output is None:
        parser.error("--output is required for generated results")
    out = args.output.resolve()
    evidence = ROOT / "evidence"
    if any(out.is_relative_to(ROOT / name) for name in ("evidence", "configs", "manifests", "src", "scripts")):
        parser.error("Choose an output outside source and reference directories")
    out.mkdir(parents=True, exist_ok=False)
    if args.stage in ("tables", "all"):
        from replay_table8 import table8
        from replay_cwru import table14
        from replay_decision_cases import decision_cases
        from replay_derivatives import adaptive_scores, runtime_scores, spectral_shift_scores
        from replay_repeated_scores import repeated_scores
        from replay_kaist_holdout import physical_case, replay_kaist_holdout

        rows, report = table8(evidence, read(evidence / "table8" / "source.json"))
        holdout = holdout_summary()
        write_csv(out / "table-03-selected-sage-fd.csv", holdout)
        md = evidence / "md-repeated"
        repeated = repeated_scores("MD-CF", md / "table6-oof.npz", read(md / "table-6-md-cf.json")["table_6"])
        write_csv(out / "table-06-md-cf-refit.csv", repeated)
        cross = evidence / "crossdataset"
        comparison = read(cross / "refit-comparison.json")
        kaist_scores = repeated_scores("KAIST", cross / "kaist-table6-oof.npz", comparison["table_6_KAIST"])
        write_csv(out / "table-06-kaist-refit.csv", kaist_scores)
        mafaulda_expected = {f"{template}__{method}": results for template, methods in
                             comparison["table_7_MAFAULDA"].items() for method, results in methods.items()}
        mafaulda_scores = repeated_scores("MAFAULDA", cross / "mafaulda-table7-oof.npz", mafaulda_expected)
        write_csv(out / "table-07-mafaulda-refit.csv", mafaulda_scores)
        write_csv(out / "table-08.csv", rows)
        write_json(out / "table-08-checks.json", report)
        write_csv(out / "table-14.csv", table14(evidence, read(evidence / "cwru" / "comparison.json")))
        ref = read(evidence / "kaist-holdout" / "numeric_comparison.json")
        write_csv(out / "kaist-boundary-recipes.csv", replay_kaist_holdout(evidence, ref))
        kaist = evidence / "kaist-holdout"
        example = read(kaist / "cases.json")["kaist::4Nm_Normal|second=0"]
        write_csv(out / "table-17.csv", physical_case(example, read(kaist / "inference-equation.json")))
        write_json(out / "table-16-recovered-cases.json", decision_cases(evidence))
        derived = evidence / "derived"
        write_csv(out / "table-09-adaptive-refit.csv", adaptive_scores(read(derived / "adaptive-replay.json")))
        write_csv(out / "table-12-spectral-shift-refit.csv", spectral_shift_scores(read(derived / "spectral-shift.json")))
        write_csv(out / "table-15-measured-cost.csv", runtime_scores(read(derived / "compact-cost.json")))
    if args.stage in ("figures", "all"):
        from plot_md_cf import plot_curves
        from plot_kaist_holdout import plot_curves as plot_kaist

        plot_curves(read(evidence / "figure-data" / "md-cf-curves.json"), out)
        plot_kaist(read(evidence / "kaist-holdout" / "numeric_comparison.json"), out)
    print(f"Verified {verified} files. Generated outputs in {out}")


if __name__ == "__main__":
    main()
