"""Recover the six CWRU Table XIV results from the retrained OOF predictions."""
from pathlib import Path

import numpy as np

from replay_table8 import f1


def table14(evidence, expected):
    with np.load(Path(evidence)/"cwru/oof.npz", allow_pickle=False) as arrays:
        labels = arrays["labels"]
        sample_ids = arrays["sample_ids"]
        if len(set(sample_ids)) != 740 or len({s.split("|second=")[0] for s in sample_ids}) != 64:
            raise ValueError("The CWRU archive must have 740 observations in 64 physical groups")
        rows = []
        for name, record in expected.items():
            prediction = arrays[name]
            if prediction.shape != labels.shape or labels.max() >= 4 or prediction.max() >= 4:
                raise ValueError(f"Invalid CWRU prediction data: {name}")
            confusion = np.zeros((4,4), dtype=int)
            np.add.at(confusion,(labels,prediction),1)
            result = 100 * float(f1(confusion).mean())
            np.testing.assert_allclose(result,record["reproduced_percent"],atol=1e-10,rtol=0)
            rows.append(dict(method=name,macro_f1_percent=result,paper_macro_f1_percent=record["expectation_percent"],
                             agrees_at_paper_precision=round(result,2)==record["expectation_percent"]))
    return rows
