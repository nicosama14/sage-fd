"""Recompute pooled repeated Macro-F1 from the verified OOF winning labels."""

import numpy as np

from xgsfd.metrics import score


def repeated_scores(dataset, bank_path, expected):
    rows = []
    with np.load(bank_path, allow_pickle=False) as bank:
        y, sample_ids, acquisitions = (bank[key] for key in ("labels", "sample_ids", "acquisitions"))
        nclasses = int(y.max()) + 1
        repetitions = len(bank["repetition_seeds"])
        if not (len(y) == len(set(sample_ids)) == len(acquisitions) and repetitions == 6):
            raise ValueError(f"{dataset}: invalid physical observation IDs or repetition count")
        for method, archive in expected.items():
            predictions = bank[method]
            if (predictions.ndim != 2 or predictions.shape[1] != len(y)
                    or predictions.max() >= nclasses
                    or (method != "teacher_CNN" and len(predictions) != repetitions)):
                raise ValueError(f"{dataset}/{method}: invalid OOF predictions")
            macro_f1 = float(np.mean([score(y, np.eye(nclasses)[p])["macro_f1"] for p in predictions]))
            np.testing.assert_allclose(100 * macro_f1, archive["reconstructed_percent"], atol=1e-10, rtol=0)
            rows.append(dict(dataset=dataset, method=method, repetitions=len(predictions),
                             reconstructed_percent=100 * macro_f1, manuscript_percent=archive["manuscript_percent"]))
    return rows
