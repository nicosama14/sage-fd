"""Render KAIST curves from hash-verified predictions and the official control table."""
import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def macro_f1(labels, probabilities):
    predicted = probabilities.argmax(axis=1)
    values = []
    for k in range(probabilities.shape[1]):
        tp = np.sum((labels == k) & (predicted == k))
        denominator = np.sum(labels == k) + np.sum(predicted == k)
        values.append(2*tp/denominator if denominator else 0.0)
    return float(np.mean(values))


def generate_figure(root, output_dir, archive=None):
    corners = read(root / "results/evidence/scaling_exposure.json")["corners"]
    baseline = read(root / "results/evidence/spectral_baseline.json")["datasets"]["KAIST"]
    expected_names = [row["name"] for row in baseline["records"]["main/IG"]["cases"]]
    assert len(expected_names) == 13
    with np.load(root / "results/predictions/KAIST/TEST.npz", allow_pickle=False) as saved:
        labels, sample_ids = saved["labels"], saved["sample_ids"]

    def series(key):
        record = corners[key]
        parts = PureWindowsPath(record["prediction_path"]).parts
        relative = Path(*parts[parts.index("results"):])
        candidates = []
        for base in (root, archive):
            if base is not None:
                path = (base / relative).resolve()
                if not path.is_relative_to(base):
                    raise ValueError("Prediction path escapes the artifact directory")
                candidates.append(path)
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Preserved scenario predictions unavailable: {key}")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["prediction_sha256"]
        with np.load(path, allow_pickle=False) as data:
            assert np.array_equal(data["sample_ids"], sample_ids)
            assert data["probabilities"].shape == (13, len(labels), 5)
            if "case_names" in data:
                assert data["case_names"].tolist() == expected_names
            metrics = np.array([macro_f1(labels, p) for p in data["probabilities"]])
        np.testing.assert_allclose([metrics[0], metrics.min()],
                                   [record["point"]["nominal"], record["point"]["worst"]],
                                   atol=1e-12, rtol=0)
        indices = [expected_names.index(name) for name in
                   ["all_-2", "all_-1", "nominal", "all_+1", "all_+2"]]
        return 100*metrics[indices], 100*metrics.min()

    plt.rcParams.update({'font.size':7,'axes.labelsize':7,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(3.5,2.65),layout='constrained')
    styles=[('IG/N1A1',r'$N_1A_1$','#1e40af','s'),('IG/N0A1',r'$N_0A_1$','#059669','^'),('IG/N1A0',r'$N_1A_0$','#d97706','d'),('IG/N0A0',r'$N_0A_0$','#dc2626','o'),('wrapper/N1A1','Wrapper $N_1A_1$','#64748b','x')]
    for key,label,color,marker in styles:
        values,minimum=series(key)
        ax.plot([-4,-2,0,2,4],values,color=color,marker=marker,lw=1.1,ms=3.3,label=label)
        if key=='IG/N1A1':ax.axhline(minimum,color=color,ls=':',lw=.8)
    ax.set(xlabel='Joint extraction-boundary shift (Hz)',ylabel='TEST Macro-F1 (%)',xticks=[-4,-2,0,2,4],ylim=(45,102),xlim=(-4.4,4.4))
    ax.legend(loc='lower right',fontsize=6.6,ncol=1,framealpha=.95)
    ax.grid(alpha=.18,lw=.5);ax.spines[['top','right']].set_visible(False)
    output_dir.mkdir(parents=True, exist_ok=False)
    output = output_dir / "03-boundary-robustness"
    for extension in ['pdf','png']:
        destination = output.with_suffix(f".{extension}")
        fig.savefig(destination,dpi=220,metadata={'CreationDate':None,'ModDate':None} if extension=='pdf' else {})
    plt.close(fig)
    print('PASS_13_FROZEN_BOUNDARY_SCENARIOS_AND_NATIVE_COLUMN_PLOT')

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-root", required=True, type=Path)
    parser.add_argument("--archive-root", type=Path, help="Optional alternate root for archived prediction files")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    archive = args.archive_root.resolve(strict=True) if args.archive_root else None
    generate_figure(args.external_root.resolve(strict=True), args.output, archive)
