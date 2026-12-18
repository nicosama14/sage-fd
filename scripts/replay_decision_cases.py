"""Replay exact log-odds decompositions across all 21 audited test decisions."""

import numpy as np

from xgsfd.io import read, sha256
from xgsfd.model import contrast


def decision_cases(evidence):
    ref = evidence / "reference-holdout"
    records = read(ref / "results/interpretation.json")["datasets"]
    rows = []
    for dataset in ("MAFAULDA", "MD-CF", "KAIST"):
        state = records[dataset]
        equation_path = ref / "models" / dataset / "equation.json"
        if sha256(equation_path) != state["equation_sha256"]:
            raise ValueError(f"{dataset}: interpretation record equation SHA-256 mismatch")
        equation = read(equation_path)
        for case in state["cases"]:
            expected = case["contrast"]
            calculated = contrast(
                case["measurements"],
                equation,
                expected["predicted_or_selected_class"],
                expected["rival_class"],
            )
            for key in ("predicted_or_selected_class", "rival_class"):
                if expected[key] != calculated[key]:
                    raise ValueError(f"{dataset}: changed class contrast for {case['sample_id']}")
            for key in ("base", "contributions", "log_odds"):
                np.testing.assert_allclose(calculated[key], expected[key], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(calculated["log_odds"], calculated["reconstructed"], rtol=0, atol=1e-12)
            rows.append(dict(dataset=dataset, sample_id=case["sample_id"],
                             true_label=case["true_class"], predicted_label=case["predicted_class"],
                             rival_label=case["rival_class"], correct=case["correct"], **calculated))
    if len(rows) != 21:
        raise ValueError(f"Expected 21 audited cases, got {len(rows)}")
    return rows
