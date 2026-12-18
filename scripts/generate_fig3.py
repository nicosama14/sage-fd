"""Render KAIST boundary-perturbation curves from verified predictions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def macro_f1(labels, predicted, classes=5):
    values = []
    for k in range(classes):
        tp = np.sum((labels == k) & (predicted == k))
        denom = np.sum(labels == k) + np.sum(predicted == k)
        values.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(values))


def generate_figure(root, output_dir):
    report = read(root / "results/fig3_kaist_factorial.json")
    order = ("all_-2", "all_-1", "nominal", "all_+1", "all_+2")
    expected_names = [item["name"] for item in report["N1A1"]["curves"]]
    assert len(expected_names) == 13
    with np.load(root / "results/kaist_factorial_predictions.npz", allow_pickle=False) as saved:
        labels = saved["labels"]
        for key in ("N0A0", "N1A0", "N0A1", "N1A1", "wrapper"):
            preds = saved[key]
            assert preds.shape == (13, len(labels))
            recomputed = [macro_f1(labels, p) for p in preds]
            np.testing.assert_allclose(recomputed, [c["macro_f1"] for c in report[key]["curves"]], atol=1e-12, rtol=0)

    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.5, 2.65), layout="constrained")
    styles = [
        ("N1A1", r"$N_1A_1$", "#1e40af", "s"),
        ("N0A1", r"$N_0A_1$", "#059669", "^"),
        ("N1A0", r"$N_1A_0$", "#d97706", "d"),
        ("N0A0", r"$N_0A_0$", "#dc2626", "o"),
        ("wrapper", r"Wrapper $N_1A_1$", "#64748b", "x"),
    ]
    for key, label, color, marker in styles:
        scores = {item["name"]: 100 * item["macro_f1"] for item in report[key]["curves"]}
        vals = [scores[nm] for nm in order]
        ax.plot([-4, -2, 0, 2, 4], vals, color=color, marker=marker, lw=1.1, ms=3.3, label=label)
        if key == "N1A1":
            ax.axhline(min(scores.values()), color=color, ls=":", lw=0.8)
    ax.set(xlabel="Joint extraction-boundary shift (Hz)", ylabel="TEST Macro-F1 (%)",
           xticks=[-4, -2, 0, 2, 4], ylim=(58, 102), xlim=(-4.4, 4.4))
    ax.legend(loc="lower right", fontsize=6.2, ncol=2, framealpha=0.95)
    ax.grid(alpha=0.18, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "03-boundary-robustness"
    for ext in ("pdf", "png"):
        fig.savefig(output.with_suffix(f".{ext}"), dpi=220,
                    metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else {})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-root", type=Path, default=REPOSITORY / "evidence/reference-holdout")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    generate_figure(args.external_root.resolve(strict=True), args.output)
