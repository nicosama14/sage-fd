"""Verify the repository integrity and regenerate all self-contained outputs."""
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
        rows.append(dict(dataset=dataset, model=source["id"], family=source["family"],
                         channels=len(source["channels"]), variables=source["variables"],
                         val_macro_f1_percent=100 * source["VAL"]["macro_f1"],
                         test_macro_f1_percent=100 * macro_f1,
                         test_accuracy_percent=100 * accuracy, observations=int(confusion.sum())))
    return rows


def reference_rows_csv(payload, datasets=None):
    rows = []
    if datasets is not None:
        for ds in datasets:
            ds_data = payload[ds]
            for name, r in ds_data["rows"].items():
                rows.append(dict(dataset=ds, entry=name, id=r["id"], family=r["family"],
                                 channels=len(r["channels"]), dimension=r["dimension"],
                                 parameters=r["parameters"], C=r["C"], recipe=r["recipe"],
                                 val_nominal_percent=r["VAL_percent"], val_min_percent=r["VAL_worst_percent"],
                                 test_nominal_percent=r["TEST_percent"], test_min_percent=r["TEST_worst_percent"]))
            best_seed = str(ds_data["best_teacher_seed"])
            t = ds_data["teachers"][best_seed]
            rows.append(dict(dataset=ds, entry="Teacher_CNN", id=f"seed_{best_seed}", family="CNN",
                             channels="", dimension="", parameters=t["parameters"], C="", recipe="",
                             val_nominal_percent=100 * t["VAL"], val_min_percent="",
                             test_nominal_percent=100 * t["TEST"], test_min_percent=""))
    else:
        for name, r in payload["rows"].items():
            rows.append(dict(entry=name, id=r["id"], family=r["family"],
                             channels=len(r["channels"]), dimension=r["dimension"],
                             parameters=r["parameters"], C=r["C"], recipe=r["recipe"],
                             val_nominal_percent=r["VAL_percent"], val_min_percent=r["VAL_worst_percent"],
                             test_nominal_percent=r["TEST_percent"], test_min_percent=r["TEST_worst_percent"]))
    return rows


def reference_latency_rows(payload):
    return [
        dict(dataset=ds, sage_channels=v["sage_channels"], cnn_channels=v["cnn_channels"],
             sage_fd_median_ms=v["SAGE_FD_median_ms"], teacher_cnn_median_ms=v["Teacher_CNN_median_ms"])
        for ds, v in payload.items()
    ]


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
    ref_root = evidence / "reference-holdout"
    if any(out.is_relative_to(ROOT / name) for name in ("evidence", "configs", "manifests", "src", "scripts")):
        parser.error("Choose an output outside source and reference directories")
    out.mkdir(parents=True, exist_ok=False)
    if args.stage in ("tables", "all"):
        from replay_cwru import table14
        from replay_decision_cases import decision_cases
        from replay_derivatives import (adaptive_scores, excluded_load_scores,
                                        excluded_speed_scores, runtime_scores,
                                        spectral_shift_scores)
        from replay_kaist_holdout import physical_case, replay_kaist_holdout
        from replay_repeated_scores import repeated_scores
        from replay_table8 import table8

        write_csv(out / "table-03-selected-sage-fd.csv", holdout_summary())
        write_csv(out / "table-03-system-comparison.csv",
                  reference_rows_csv(read(ref_root / "results/table3.json"), ("MAFAULDA", "MD-CF", "KAIST")))
        write_csv(out / "table-04-md-cf-ablation.csv",
                  reference_rows_csv(read(ref_root / "results/table4_md_cf.json")))
        write_csv(out / "table-05-kaist-controls.csv",
                  reference_rows_csv(read(ref_root / "results/table5_kaist.json")))

        md = evidence / "md-repeated"
        write_csv(out / "table-06-md-cf.csv",
                  repeated_scores("MD-CF", md / "table6-oof.npz", read(md / "table-6-md-cf.json")["table_6"]))
        cross = evidence / "crossdataset"
        cross_scores = read(cross / "table-6-7-scores.json")
        write_csv(out / "table-06-kaist.csv",
                  repeated_scores("KAIST", cross / "kaist-table6-oof.npz", cross_scores["table_6_KAIST"]))
        mafaulda_expected = {f"{template}__{method}": results for template, methods in
                             cross_scores["table_7_MAFAULDA"].items() for method, results in methods.items()}
        write_csv(out / "table-07-mafaulda.csv",
                  repeated_scores("MAFAULDA", cross / "mafaulda-table7-oof.npz", mafaulda_expected))

        rows, report = table8(evidence, read(evidence / "table8" / "source.json"))
        write_csv(out / "table-08.csv", rows)
        write_json(out / "table-08-checks.json", report)

        derived = evidence / "derived"
        write_csv(out / "table-09-adaptive.csv", adaptive_scores(read(derived / "adaptive-replay.json")))
        cond = read(evidence / "condition-transfer" / "table-10-11-scores.json")
        write_csv(out / "table-10-excluded-speeds.csv", excluded_speed_scores(cond))
        write_csv(out / "table-11-matched-loads.csv", excluded_load_scores(cond))
        write_csv(out / "table-12-spectral-shift.csv", spectral_shift_scores(read(derived / "spectral-shift.json")))
        write_csv(out / "table-14.csv", table14(evidence, read(evidence / "cwru" / "comparison.json")))
        write_csv(out / "table-15-measured-cost.csv", runtime_scores(read(derived / "compact-cost.json")))
        write_csv(out / "table-15-reference-latency.csv",
                  reference_latency_rows(read(ref_root / "results/reference_latency.json")))

        ref_kaist = read(ref_root / "results/fig3_kaist_factorial.json")
        write_csv(out / "kaist-boundary-recipes.csv", replay_kaist_holdout(evidence, ref_kaist))
        write_json(out / "table-16-audited-cases.json", decision_cases(evidence))
        write_csv(out / "table-17.csv", physical_case(evidence))

    if args.stage in ("figures", "all"):
        from generate_decision_audits import generate_figure as plot_audits
        from generate_fig2 import generate_figure as plot_geometries
        from plot_kaist_holdout import plot_curves as plot_kaist
        from plot_md_cf import plot_curves as plot_md_cf

        plot_geometries(ref_root, out)
        plot_kaist(read(ref_root / "results/fig3_kaist_factorial.json"), out)
        plot_md_cf(read(evidence / "figure-data" / "md-cf-curves.json"), out)
        plot_audits(ref_root, out)

    print(f"Verified {verified} files. Generated outputs in {out}")


if __name__ == "__main__":
    main()
