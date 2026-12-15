"""Recompute the KAIST reference diagnostics from the newly trained predictors."""
import numpy as np

from replay_table8 import f1


def replay_kaist_holdout(evidence, expected):
    choices=("N0A0","N1A0","N0A1","N1A1")
    result=[]
    with np.load(evidence/"kaist-holdout/predictions.npz",allow_pickle=False) as z:
        targets=z["labels"]
        if len(targets)!=600 or len(set(z["sample_ids"]))!=600:
            raise ValueError("The KAIST original TEST set has 600 physical seconds")
        for mode in choices:
            values=[]
            predictions=z[mode]
            if predictions.shape!=(13,len(targets)):
                raise ValueError("The boundary analysis requires 13 original views")
            for classes in predictions:
                confusion=np.zeros((5,5),dtype=int)
                np.add.at(confusion,(targets,classes),1)
                values.append(float(f1(confusion).mean()))
            np.testing.assert_allclose(values,[v["macro_f1"] for v in expected[mode]["curves"]],atol=1e-12,rtol=0)
            result.append(dict(fitting_recipe=mode,nominal_test_macro_f1_percent=100*values[0],
                               worst_case_test_macro_f1_percent=100*min(values)))
    return result



def physical_case(case, model):
    from xgsfd.model import contrast

    features = np.asarray(case["measurements"])
    reference = np.asarray(model["TRAIN_reference"])
    result = contrast(features, model, 0, 1)
    terms = result["contributions"]
    np.testing.assert_allclose(terms, case["audit"]["contributions"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(result["log_odds"], result["reconstructed"], atol=1e-12, rtol=0)
    return [dict(descriptor=name, measured=features[i], training_reference=reference[i], contribution=terms[i])
            for i,name in enumerate(("level_db", "relative_power", "centroid_hz", "spread_hz", "normalized_entropy"))]
