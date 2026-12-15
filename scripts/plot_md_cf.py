"""Regenerate Figs. 4 and 5 from the archived plotting values."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


STYLES = [
    ("IG", "#2166ac", "o"), ("Fisher max-pair", "#d55e00", "s"),
    ("Ridge portfolio", "#555555", "^"), ("Uniform", "#b89d00", "D"),
    ("Untrained IG", "#8a62a6", "x"),
]


def plot_curves(data, output):
    parameters = {"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                  "ytick.labelsize": 6.5, "pdf.fonttype": 42}
    for series, styles, stem, x_label, y_label, y_limits, legend in (
        (data["budgets"], STYLES, "04-feature-budget", "Explicit variables",
         "Mean OOF Macro-F1 (%)", (68, 92), "lower right"),
        (data["excluded_speeds_rpm"], STYLES[:4], "05-excluded-speed",
         "Excluded TEST speed (RPM)", "TEST Macro-F1 (%)", (40, 102), "lower left"),
    ):
        with plt.rc_context(parameters):
            fig, ax = plt.subplots(figsize=(3.5, 2.4), layout="constrained")
            x = sorted(map(int, series))
            for label, color, marker in styles:
                y = [100 * series[str(k)][label] for k in x]
                ax.plot(x, y, marker=marker, color=color, label=label, lw=1.1, ms=3.5)
            ax.set(xlabel=x_label, ylabel=y_label, xticks=x, ylim=y_limits)
            ax.legend(loc=legend, fontsize=6.5, framealpha=.95)
            ax.grid(alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
            fig.savefig(output / f"{stem}.pdf", dpi=220, metadata={"CreationDate":None, "ModDate":None})
            plt.close(fig)
