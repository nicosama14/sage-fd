"""Plot exact class contrasts and render the manuscript's illustrative case table."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(REPOSITORY/"src"))
from xgsfd.features import variable_dictionary
from xgsfd.model import contrast as replay_contrast
CLASS_NAMES = {"healthy": "Healthy", "imbalance": "Imbalance",
               "misalignment": "Misalignment", "looseness": "Looseness",
               "bearing_ball_fault": "Ball fault", "bearing_cage_fault": "Cage fault",
               "bearing_inner_race": "Inner race", "bearing_outer_race": "Outer race"}
SYMBOLS = {"level_db": r"$\ell$ (dB)", "relative_power": r"$\rho$",
           "centroid_hz": r"$\mu$ (Hz)", "spread_hz": r"$\sigma$ (Hz)",
           "normalized_entropy": r"$H$", "micro_log_power": r"$\psi$ (dB)"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def term_label(term, dataset):
    channel = "Ch" + str(term["channel_index"])
    lo, hi = term["centers_Hz"]
    return f"{channel} [{lo}, {hi}] " + SYMBOLS[term["descriptor"]]


def scientific_tex(value):
    if value == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(value))))
    return f"{value/10**exponent:.1f}" + r"\times10^{" + str(exponent) + "}"


def generate_figure(root, output_dir):
    source = root / "results/interpretation.json"
    records = read(source)
    selections = read(REPOSITORY / "manifests/selection.json")["datasets"]
    chosen, residuals, table = {}, [], []
    for dataset, state in records["datasets"].items():
        assert state["model_sha256"] == selections[dataset]["model_sha256"]
        equation = root / "models" / dataset / "equation.json"
        assert hashlib.sha256(equation.read_bytes()).hexdigest() == selections[dataset]["equation_sha256"]
        eq = read(equation)
        settings = read(root / "models" / dataset / "settings.json")
        variables = variable_dictionary(eq["channel_intervals"], eq["family"], settings["channels"])
        for case in state["cases"]:
            contrast = case["contrast"]
            replay = replay_contrast(case["measurements"], eq, contrast["predicted_or_selected_class"], contrast["rival_class"])
            np.testing.assert_allclose(replay["contributions"], contrast["contributions"], atol=1e-12, rtol=0)
            for term in case["top_terms"]:
                expected = variables[term["index"]]
                for key in ["descriptor", "channel_index", "region", "centers_Hz", "units"]:
                    assert term[key] == expected[key], (dataset, term["index"], key)
                assert abs(term["contribution"] - replay["contributions"][term["index"]]) < 1e-12
            rebuilt = contrast["base"] + np.asarray(contrast["contributions"]).sum()
            np.testing.assert_allclose(rebuilt, contrast["reconstructed"], atol=1e-14, rtol=0)
            residuals.append(abs(contrast["log_odds"]-rebuilt))
        second_class = "misalignment" if dataset == "MD-CF" else "imbalance"
        chosen[dataset] = [
            next(c for c in state["cases"] if c["correct"] and c["true_class"] == "healthy"),
            next(c for c in state["cases"] if c["correct"] and c["true_class"] == second_class),
            next(c for c in state["cases"] if not c["correct"]),
        ]
        for case in chosen[dataset]:
            c = case["contrast"]
            terms = "; ".join(term_label(t, dataset) + " ($" + f"{t['contribution']:+.2f}" + "$)"
                              for t in case["top_terms"][:3])
            residual = abs(c["log_odds"]-c["reconstructed"])
            prediction = CLASS_NAMES[case["predicted_class"]] + " (" + CLASS_NAMES[case["rival_class"]] + ")"
            table.append(" & ".join([
                dataset, CLASS_NAMES[case["true_class"]], prediction,
                "$" + f"{c['base']:+.3f}" + "$", terms, "$" + f"{c['log_odds']:+.3f}" + "$",
                "$" + scientific_tex(residual) + "$"]) + r" \\")
        if dataset != "KAIST":
            table.append(r"\midrule")

    output_dir.mkdir(parents=True, exist_ok=False)
    output_table = output_dir / "16-decision-audit-rows.tex"
    heading = "% Illustrative class contrasts computed from the evaluated classifiers."
    output_table.write_text(heading + "\n" + r"\newcommand{\decisionauditrows}{%" +
                            "\n" + "\n".join(table) + "\n}\n", encoding="utf-8")

    plt.rcParams.update({'font.size': 6.5, 'axes.titlesize': 7, 'axes.labelsize': 6.5,
                         'xtick.labelsize': 6, 'ytick.labelsize': 6.5, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), layout='constrained')
    panels=[('MAFAULDA',chosen['MAFAULDA'][0]),('MAFAULDA',chosen['MAFAULDA'][2]),
            ('KAIST',chosen['KAIST'][0])]
    for letter,ax,(dataset,case) in zip('abc',axes,panels):
        c=case['contrast']; top=case['top_terms']
        remainder=float(np.asarray(c['contributions']).sum()-sum(t['contribution'] for t in top))
        values=[c['base']]+[t['contribution'] for t in top]+[remainder,c['log_odds']]
        labels=['Reference term']+[f"Ch{t['channel_index']}/B{t['region']+1} "+SYMBOLS[t['descriptor']] for t in top]+[
            f"Other {len(c['contributions'])-len(top)} features",'Net log-odds']
        np.testing.assert_allclose(sum(values[:-1]),values[-1],atol=3e-13,rtol=0)
        colors=['#6366F1']+['#10B981' if v>=0 else '#EF4444' for v in values[1:-1]]+['#1E3A8A']
        y=np.arange(len(values))[::-1]
        ax.barh(y,values,color=colors,height=0.55,edgecolor='#0F172A',lw=0.5)
        limit=max(abs(np.asarray(values)))
        for yi,v,color in zip(y,values,colors):
            ax.text(v+(0.035*limit if v>=0 else -0.035*limit),yi,f'{v:+.2f}',
                    va='center',ha='left' if v>=0 else 'right',fontsize=6.2,weight='bold',color=color)
        ax.set_xlim(min(0,min(values))-0.65*limit,max(values)+0.65*limit)
        ax.set_yticks(y,labels)
        ax.axvline(0,color='#64748B',ls='--',lw=0.8)
        ax.grid(axis='x',color='#E2E8F0',lw=0.6)
        ax.set_axisbelow(True)
        outcome='Correct' if case['correct'] else 'False alarm'
        ax.set_title(f'({letter}) SAGE-FD: {dataset}, {outcome}\n'
                     f"{CLASS_NAMES[case['predicted_class']]} vs {CLASS_NAMES[case['rival_class']]}",
                     fontsize=7,weight='bold',color='#1E3A8A',pad=9)
        ax.set_xlabel('Additive log-odds contribution')
    output = output_dir / "06-decision-audits"
    for extension in ("pdf", "png"):
        fig.savefig(output.with_suffix(f".{extension}"), dpi=300, metadata={"CreationDate":None,"ModDate":None} if extension=="pdf" else {})
    plt.close(fig)
    print(f"Figure 4 and nine audit rows: 21 cases checked; max log-odds residual {max(residuals):.8e}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    generate_figure(args.external_root.resolve(strict=True), args.output)
