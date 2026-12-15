"""Replay six MD-CF and KAIST examples reported in the numerical audit."""

import numpy as np

from xgsfd.io import read, sha256
from xgsfd.model import contrast


def decision_cases(evidence):
    sources = {
        "MD-CF": (evidence / "md-reference/refitted-equation.json",
                  evidence / "md-reference/audits.json", "features", "outcome"),
        "KAIST": (evidence / "kaist-holdout/inference-equation.json",
                  evidence / "kaist-holdout/cases.json", "measurements", "audit"),
    }
    recovered = read(evidence / "decision-audit/recovered-cases.json")
    rows = []
    for dataset, (equation_path, cases_path, features_key, contrast_key) in sources.items():
        equation = read(equation_path)
        cases = [(label, case[features_key], case[contrast_key], "recorded_identity")
                 for label, case in read(cases_path).items()]
        record = recovered[dataset]
        if sha256(equation_path) != record["equation_sha256"]:
            raise ValueError(f"{dataset}: recovered case uses a different equation")
        case = record["case"]
        cases.append((f"{case['acquisition_id']}|second={case['second']}", case["measurements"],
                      case["outcome"], "recovered_from_displayed_contrast"))
        for label, features, expected, provenance in cases:
            calculated = contrast(features, equation)
            for key in ("predicted_or_selected_class", "rival_class"):
                if expected[key] != calculated[key]:
                    raise ValueError(f"{dataset}: changed class contrast for {label}")
            for key in ("base", "contributions", "log_odds"):
                np.testing.assert_allclose(calculated[key], expected[key], rtol=1e-8, atol=1e-8)
            np.testing.assert_allclose(calculated["log_odds"], calculated["reconstructed"], rtol=0, atol=1e-11)
            rows.append(dict(dataset=dataset, case=label, identity_provenance=provenance, **calculated))
    return rows
