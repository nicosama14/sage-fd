"""Plot the five boundary-perturbation curves on the KAIST reference holdout."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_curves(report, output):
    order = ("all_-2", "all_-1", "nominal", "all_+1", "all_+2")
    style = (
        ("N1A1", r"$N_1A_1$", "#1e40af", "s"),
        ("N0A1", r"$N_0A_1$", "#059669", "^"),
        ("N1A0", r"$N_1A_0$", "#d97706", "d"),
        ("N0A0", r"$N_0A_0$", "#dc2626", "o"),
        ("wrapper", r"Wrapper $N_1A_1$", "#64748b", "x"),
    )
    opts = {"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42}
    with plt.rc_context(opts):
        fig, ax = plt.subplots(figsize=(3.5, 2.65), layout="constrained")
        for key, label, color, marker in style:
            scores = {item["name"]: 100 * item["macro_f1"] for item in report[key]["curves"]}
            ax.plot([-4, -2, 0, 2, 4], [scores[k] for k in order], color=color, marker=marker, lw=1.1, ms=3.3, label=label)
            if key == "N1A1":
                ax.axhline(min(scores.values()), color=color, ls=":", lw=0.8)
        ax.set(xlabel="Joint extraction-boundary shift (Hz)", ylabel="TEST Macro-F1 (%)",
               xticks=[-4, -2, 0, 2, 4], ylim=(58, 102), xlim=(-4.4, 4.4))
        ax.legend(loc="lower right", fontsize=6.2, ncol=2, framealpha=0.95)
        ax.grid(alpha=0.18, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(output / "03-boundary-robustness.pdf", dpi=220, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
