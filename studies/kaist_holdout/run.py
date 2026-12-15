"""Refit the four localized KAIST boundary recipes on the recovered original holdout."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/sub) for sub in ("src","studies/table8","studies/cwru")]

import numpy as np
from threadpoolctl import threadpool_limits

from common import digest, evaluate, fit_grid, read, save, sha256
from kaist_baselines import Prepared
from xgsfd.model import contrast


class RecordedCorpus:
    """Expose reconstructed seconds in recording order to the shared fit routine."""

    def __init__(self, prepared):
        self.samples = [dict(acquisition_id=row["acquisition_id"], class_id=row["class_id"], segment_index=i,
                             sample_id=f"KAIST|{row['acquisition_id']}|second={i}|all_channels")
                        for row in prepared.parents for i in range(row["stop"]-row["start"])]
        self.labels = np.array([row["class_id"] for row in self.samples])

    def indices(self, roles, role):
        return np.flatnonzero([roles[row["acquisition_id"]]==role for row in self.samples])

    def role_samples(self, indices, role):
        return [dict(self.samples[i],role=role) for i in indices]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-kaist",type=Path,required=True,help="KAIST preparation made by studies/table8/run.py")
    parser.add_argument("--output",type=Path,required=True,help="New output directory")
    args=parser.parse_args()
    output=args.output.resolve()
    prepared=Prepared(args.prepared_kaist.resolve(strict=True))
    evidence=ROOT/"evidence/kaist-holdout"
    lock=read(evidence/"recovered_roles.json")
    expected=read(evidence/"numeric_comparison.json")
    roles=lock["roles"]
    corpus=RecordedCorpus(prepared)
    if set(roles)!={r["acquisition_id"] for r in corpus.samples}:
        raise ValueError("The prepared data does not contain the recovered physical recordings")
    geometry=lock["geometry"]
    if len(geometry)!=4 or any(bounds!=geometry[0] for bounds in geometry):
        raise ValueError("Expected the original shared two-window design on four channels")
    x=prepared.descriptor_views(geometry[0],"spectral5",True)
    output.mkdir(parents=True,exist_ok=False)
    fitted={}
    weights={}
    with threadpool_limits(limits=4):
        for recipe in ("N0A0","N1A0","N0A1","N1A1"):
            row=fit_grid(corpus,roles,x,recipe,[lock["C"]],"KAIST-L2-IG1734")[0]
            fitted[recipe]=dict(row,geometry=geometry,family="spectral5")
            model=row["model"]
            file=output/(recipe+"-fit.npz")
            np.savez_compressed(file,coef=model.coef_,intercept=model.intercept_,mean=row["mean"],std=row["std"])
            weights[recipe]=sha256(file)
        save(output/"selection_lock.json",dict(role_sha256=digest(roles),fit_sha256=weights,TEST_used_for_selection=False))
        rows={}
        for recipe,row in fitted.items():
            r=evaluate(corpus,roles,row,x,output/recipe)
            percent=[100*r[k] for k in ("VAL","VAL_worst","TEST","TEST_worst")]
            np.testing.assert_allclose(percent,expected[recipe]["reproduced_percent"],atol=1e-10,rtol=0)
            rows[recipe]=percent
            print(recipe,[round(a,4) for a in percent])
            if recipe=="N1A1":
                benchmark=read(evidence/"inference-equation.json")
                with np.load(r["equation_file"],allow_pickle=False) as eq:
                    model=dict(family="spectral5",channel_intervals=geometry,beta=eq["beta"],intercept=eq["intercept"],
                               TRAIN_reference=eq["TRAIN_reference"])
                np.testing.assert_allclose(model["beta"],benchmark["beta"],atol=1e-8,rtol=1e-8)
                audits={}
                for case, frozen in read(evidence/"cases.json").items():
                    identity, second=case.rsplit("|second=",1)
                    i=next(i for i,s in enumerate(corpus.samples) if s["acquisition_id"]==identity and s["segment_index"]==int(second))
                    data=frozen["audit"]
                    audit=contrast(x[0,i],model,data["predicted_or_selected_class"],data["rival_class"])
                    np.testing.assert_allclose(audit["log_odds"],data["log_odds"],atol=1e-8,rtol=1e-8)
                    audits[case]=audit
                save(output/"audits.json",audits)
        save(output/"summary.json",rows)


if __name__=="__main__":
    main()
