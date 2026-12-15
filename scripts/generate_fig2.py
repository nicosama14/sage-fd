"""Connect real TRAIN spectra and IG proposals to VAL-adopted measurement maps."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))
from xgsfd.data import Dataset
from xgsfd.features import variable_dictionary
from xgsfd.guidance import frequency_profile
from xgsfd.regions import channel_subset, coverage_regions, narrow_regions

COLORS = ["#DBEAFE", "#FEF3C7", "#DCFCE7", "#F3E8FF"]
LOCAL_COLORS = ["#FCA5A5", "#93C5FD"]
INK, GREY, RED, BLUE = "#334155", "#7C8795", "#B91C1C", "#2563EB"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#94A3B8")
    ax.tick_params(colors=INK, length=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#CBD5E1", alpha=0.4, lw=0.5)


def cohort_psd(root, dataset, directory):
    """Equal-class mean of the discovery PSDs over all teacher input channels."""
    cohort = read(directory / "cohort.json")
    assert cohort["role"] == "TRAIN"
    store = Dataset(root, dataset, "TRAIN")
    lookup = {(row["acquisition_id"], row["segment_index"]): i
              for i, row in enumerate(store.samples)}
    samples = cohort["samples"]
    assert len({row["acquisition_id"] for row in samples}) == len(samples)
    counts = Counter(row["class_id"] for row in samples)
    assert set(counts) == set(range(len(store.settings["labels"])))
    channels = list(range(len(store.settings["channels"])))
    sums = {k: np.zeros(store.settings["frequency_bins"], dtype=np.float64) for k in counts}
    observations = []
    for row in samples:
        assert row["role"] == "TRAIN" and row["dataset"] == dataset
        index = lookup[(row["acquisition_id"], row["segment_index"])]
        frozen = store.samples[index]
        assert all(row[key] == frozen[key] for key in
                   ["class_id", "sample_id", "offset_samples"])
        psd = store.psd(index, channels)
        block = np.stack([psd[c] for c in channels])
        assert np.isfinite(block).all() and np.all(block >= 0)
        sums[row["class_id"]] += block.astype(np.float64).mean(axis=(0, 2))
        observations.append({"sample_id": row["sample_id"],
                             "all_channel_PSD_sha256": hashlib.sha256(block.tobytes()).hexdigest()})
    mean = np.mean([sums[k]/counts[k] for k in sorted(counts)], axis=0)
    assert np.isfinite(mean).all() and mean.max() > 0
    relative_db = 10*np.log10(np.maximum(mean/mean.max(), 1e-30))
    record = {"cohort_count": len(samples), "class_counts": dict(sorted(counts.items())),
              "cohort_sha256": sha256(directory / "cohort.json"),
              "PSD_channels": channels,
              "PSD_aggregation": "mean of class means; one frozen discovery second per acquisition; "
                                 "linear PSD averaged over five frames and all teacher input channels",
              "PSD_display": "10log10(mean_PSD/max_frequency(mean_PSD)); no smoothing",
              "mean_linear_PSD_sha256": hashlib.sha256(mean.tobytes()).hexdigest(),
              "relative_PSD_dB_range": [float(relative_db.min()), float(relative_db.max())],
              "observations": observations}
    return relative_db, record


def connector(fig, start, end, y, label=None):
    fig.add_artist(FancyArrowPatch((start, y), (end, y), transform=fig.transFigure,
                                  arrowstyle="-|>", mutation_scale=9, lw=0.8, color="#64748B"))
    if label:
        fig.text((start+end)/2, y+0.018, label, ha="center", fontsize=6.8, color=INK)


def feature_box(fig, base, family, count, description):
    offset = 0.118 if family in {"spectral5 / C2", "micro5 / P4"} else 0.099
    x, y, width, height = 0.704, base-offset, 0.272, 0.052
    box = FancyBboxPatch((x, y), width, height, transform=fig.transFigure,
                                  boxstyle="round,pad=0.004,rounding_size=0.007",
                                  facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.6)
    fig.add_artist(box)
    fig._sagefd_feature_boxes = getattr(fig, "_sagefd_feature_boxes", []) + [box]
    fig.text(x+width/2, y+0.035, f"{family}: {count} variables", ha="center",
             va="center", fontsize=7.4, weight="bold")
    fig.text(x+width/2, y+0.014, description, ha="center", va="center", fontsize=6.8)


def map_style(ax, channels, limit):
    ax.set_xlim(limit)
    ax.set_yticks(channels)
    ax.tick_params(labelsize=6.8, length=2, pad=2)
    ax.xaxis.labelpad = 2
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#94A3B8")
    ax.text(-0.035, 1.04, "Ch.", transform=ax.transAxes, ha="center", fontsize=6.8)


def rectangle(ax, a, b, channel, color, edge="#64748B", width=0.5):
    # Each native frequency bin occupies +/-1 Hz around its 2+2*f center.
    ax.add_patch(Rectangle((1+2*a, channel-0.36), 2*(b-a), 0.72,
                           facecolor=color, edgecolor=edge, lw=width))


def generate_figure(root, output_dir):
    selections = read(REPOSITORY / "manifests/selection.json")["datasets"]
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 7, "axes.titlesize": 7,
                         "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
                         "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK})
    fig = plt.figure(figsize=(7.2, 6.0))
    for x, heading in [(0.195, "TRAIN spectra and IG"), (0.515, "Guided proposals"),
                       (0.84, "SAGE-FD measurements")]:
        fig.text(x, 0.974, heading, ha="center", fontsize=8.8, weight="bold")
    provenance = {"datasets": {}, "training_performed": False, "input_role": "TRAIN",
                  "frequency_spacing_hz": 2, "curve_smoothing": False,
                  "geometry_source": "adopted equation.json",
                  "display": "separate PSD and frequency-IG axes; proposal criteria; "
                             "VAL-adopted channel-frequency intraband measurement maps",
                  "map_frequency_convention": "native bins [a,b) drawn from edge 1+2*a to "
                                              "edge 1+2*b Hz; reported ranges give bin centers"}

    for letter, top, dataset in zip("abc", [0.94, 0.62, 0.30], ["MAFAULDA", "MD-CF", "KAIST"]):
        selected = selections[dataset]
        directory = root / "construction/guidance" / dataset / str(selected["guide_seed"])
        equation_path = root / "models" / dataset / "equation.json"
        assert sha256(equation_path) == selected["equation_sha256"]
        equation = read(equation_path)
        assert equation["model_sha256"] == selected["model_sha256"]
        active = [i for i, bands in enumerate(equation["channel_intervals"]) if bands]
        assert active == selected["channels"] and equation["family"] == selected["family"]
        regions = equation["channel_intervals"][active[0]]
        assert all(equation["channel_intervals"][c] == regions for c in active)
        settings = read(root / "data/prepared" / dataset / "settings.json")
        dictionary = variable_dictionary(equation["channel_intervals"], equation["family"], settings["channels"])
        assert len(dictionary) == selected["variables"] == len(equation["beta"][0])
        with np.load(directory / "profiles.npz", allow_pickle=False) as archive:
            profile = archive["IG"].copy()
        ranking = np.asarray(read(directory / "channels.json")["IG"])
        with np.load(directory / "profile_details.npz", allow_pickle=False) as details:
            np.testing.assert_allclose(frequency_profile(details["IG_positive_pcc"]), profile,
                                       rtol=1e-10, atol=1e-12)
            mass = details["IG_absolute_class_sensor_mass"]
            np.testing.assert_allclose((mass/mass.sum(1, keepdims=True)).mean(0), ranking,
                                       rtol=1e-10, atol=1e-12)
        assert np.isfinite(profile).all() and np.all(profile >= 0) and np.isclose(profile.sum(), 1)
        frequency = 2+2*np.arange(len(profile))
        psd_db, record = cohort_psd(root, dataset, directory)
        assert len(psd_db) == len(profile) and len(ranking) == len(equation["channel_intervals"])
        record.update({"guide_seed": selected["guide_seed"], "active_channels": active,
                       "profiles_sha256": sha256(directory / "profiles.npz"),
                       "profile_details_sha256": sha256(directory / "profile_details.npz"),
                       "channels_sha256": sha256(directory / "channels.json"),
                       "equation_sha256": sha256(equation_path),
                       "channel_intervals": equation["channel_intervals"],
                       "frequency_IG_display": "100 times frozen class-excess frequency profile g_f; "
                                               "all teacher channels; no smoothing",
                       "region_frequency_IG_mass_percent": [float(100*profile[a:b].sum()) for a, b in regions],
                       "feature_count": len(dictionary), "measurement_dictionary": dictionary,
                       "full_channel_power_context": active if equation["family"] == "spectral5" else [],
                       "guidance_reconstruction_verified": True,
                       "adopted_geometry_reconstruction_verified": True})
        provenance["datasets"][dataset] = record
        base = top-0.183
        ticks = [0, 2500, 5000] if dataset == "MAFAULDA" else [0, 4000, 8000] if dataset == "MD-CF" else [0, 5000, 10000]
        limit = (0, frequency[-1]+2)
        fig.text(0.075, top, f"({letter}) {dataset}  (n = {record['cohort_count']})",
                 fontsize=9, weight="bold")
        psd = fig.add_axes([0.075, base+0.087, 0.245, 0.063])
        style(psd)
        psd.plot(frequency, psd_db, color=GREY, lw=0.55)
        floor = 10*np.floor(psd_db.min()/10)
        psd.set(xlim=limit, ylim=(floor-2, 3), yticks=[floor, 0], xticks=ticks, ylabel="PSD (dB)")
        psd.tick_params(labelbottom=False, length=2, pad=2)
        guide = fig.add_axes([0.075, base+0.005, 0.245, 0.062], sharex=psd)
        style(guide)
        guide.plot(frequency, 100*profile, color=RED, lw=0.55)
        guide.set(ylim=(0, 1.12*100*profile.max()), xticks=ticks,
                  yticks=[0, round(float(100*profile.max()), 2)],
                  ylabel="IG (%/bin)", xlabel="Frequency (Hz)")
        guide.tick_params(length=2, pad=2)
        connector(fig, 0.343, 0.390, base+0.075)
        criterion = fig.add_axes([0.425, base, 0.18, 0.15])
        style(criterion)
        criterion.tick_params(length=2, pad=2)
        connector(fig, 0.627, 0.691, base+0.075, "VAL")
        painted = []

        if dataset == "MAFAULDA":
            assert channel_subset(ranking, 2) == active
            assert regions == [[0, len(profile)//2], [len(profile)//2, len(profile)]]
            record["channel_IG_mass_percent"] = (100*ranking).tolist()
            fig.text(0.515, top, "Absolute channel IG", ha="center", fontsize=7.9)
            criterion.barh(np.arange(len(ranking)), 100*ranking, height=0.65,
                           color=[BLUE if c in active else "#CBD5E1" for c in range(len(ranking))])
            criterion.set(xlim=(0, 23), ylim=(len(ranking)-0.5, -0.5), yticks=np.arange(len(ranking)),
                          xticks=[0, 10, 20], xlabel="IG mass (%)")
            for c in active:
                criterion.text(100*ranking[c]-0.5, c, f"{100*ranking[c]:.1f}",
                               va="center", ha="right", color="white", fontsize=6.5)
            fig.text(0.84, top, "2 channels Ã— 2 uniform bands", ha="center", fontsize=7.7)
            geometry = fig.add_axes([0.71, base, 0.26, 0.15])
            map_style(geometry, list(range(len(ranking))), limit)
            geometry.set(ylim=(len(ranking)-0.5, -0.5), xticks=ticks, xlabel="Frequency (Hz)")
            for c in range(len(ranking)):
                rectangle(geometry, 0, len(profile), c, "#F1F5F9", "#CBD5E1", 0.35)
                if c in active:
                    for j, (a, b) in enumerate(regions):
                        rectangle(geometry, a, b, c, COLORS[j])
                        painted.append((c, a, b))
                        geometry.text((frequency[a]+frequency[b-1])/2, c, f"B{j+1}",
                                      va="center", ha="center", fontsize=7)
            for tick, c in zip(geometry.get_yticklabels(), range(len(ranking))):
                tick.set_color(BLUE if c in active else "#94A3B8")
                tick.set_weight("bold" if c in active else "normal")
            feature_box(fig, base, "spectral5 / C2", len(dictionary),
                        "2 channels Ã— 2 bands Ã— 5 descriptors")

        elif dataset == "MD-CF":
            assert coverage_regions(profile, 4) == regions
            cdf = 100*np.cumsum(profile)
            fig.text(0.515, top, "IG coverage quantiles", ha="center", fontsize=7.9)
            criterion.plot(frequency, cdf, color=RED, lw=1)
            for j, (a, b) in enumerate(regions):
                criterion.axvspan(1+2*a, 1+2*b, color=COLORS[j], zorder=0)
                criterion.text((frequency[a]+frequency[b-1])/2, 96, f"Q{j+1}",
                               ha="center", va="top", fontsize=6.4)
                if j < 3:
                    cut = frequency[b-1]
                    criterion.vlines(cut, 0, cdf[b-1], color=INK, lw=0.6, ls=":")
                    criterion.plot(cut, cdf[b-1], "o", color=RED, ms=2.2)
            criterion.set(xlim=limit, ylim=(0, 108), xticks=ticks, yticks=[0, 25, 50, 75, 100],
                          xlabel="Frequency (Hz)")
            criterion.text(0, 1.035, "Cumulative IG (%)", transform=criterion.transAxes, fontsize=6.8)
            fig.text(0.84, top, "1 channel Ã— 20 power subbands", ha="center", fontsize=7.7)
            geometry = fig.add_axes([0.71, base, 0.26, 0.15])
            map_style(geometry, [0], limit)
            geometry.set(ylim=(1.5, -1.5), xticks=ticks, xlabel="Frequency (Hz)")
            edges_by_region = []
            for j, (a, b) in enumerate(regions):
                edges = np.linspace(a, b, 6, dtype=int)
                edges_by_region.append(edges.tolist())
                for start, end in zip(edges[:-1], edges[1:]):
                    rectangle(geometry, start, end, 0, COLORS[j], "#64748B", 0.4)
                    painted.append((0, int(start), int(end)))
                geometry.add_patch(Rectangle((1+2*a, -0.36), 2*(b-a), 0.72,
                                              fill=False, edgecolor=INK, lw=0.8))
                geometry.text((frequency[a]+frequency[b-1])/2, -0.57, f"Q{j+1}",
                              ha="center", va="center", fontsize=6.8)
            record["micro5_bin_edges"] = edges_by_region
            geometry.text(0.5, 0.24, "5 power subbands per region", transform=geometry.transAxes,
                          ha="center", fontsize=6.8)
            feature_box(fig, base, "micro5 / P4", len(dictionary),
                        "1 channel Ã— 4 regions Ã— 5 powers")

        else:
            assert narrow_regions(profile, 2, width=32) == regions
            scores = np.convolve(profile, np.ones(32), mode="valid")
            centers = frequency[:len(scores)]+31
            record["window_width_bins"] = 32
            record["window_nominal_width_hz"] = 64
            record["window_bin_centers_hz"] = [[int(frequency[a]), int(frequency[b-1])] for a, b in regions]
            record["selected_window_IG_mass_percent"] = [float(100*scores[a]) for a, _ in regions]
            record["map_display"] = "two frequency-axis zooms; omitted interval shown by break marks"
            fig.text(0.515, top, "32-bin IG window mass", ha="center", fontsize=7.9)
            criterion.plot(centers, 100*scores, color=RED, lw=0.6)
            for j, (a, b) in enumerate(regions):
                criterion.scatter(centers[a], 100*scores[a], s=12, facecolor=LOCAL_COLORS[j],
                                  edgecolor=INK, linewidth=0.5, zorder=3)
                criterion.annotate(f"R{j+1}", (centers[a], 100*scores[a]), xytext=(5, 3),
                                   textcoords="offset points", fontsize=6.8)
            criterion.set(xlim=(-200, frequency[-1]+202), ylim=(0, 2.65), xticks=ticks,
                          yticks=[0, 1, 2], xlabel="Window center (Hz)")
            criterion.text(0, 1.035, "IG mass (%)", transform=criterion.transAxes, fontsize=6.8)
            fig.text(0.84, top, "4 channels; local-window detail", ha="center", fontsize=7.7)
            for j, ((a, b), color) in enumerate(zip(regions, LOCAL_COLORS)):
                geometry = fig.add_axes([0.71+0.14*j, base, 0.12, 0.15])
                lo, hi = frequency[a]-9, frequency[b-1]+11
                map_style(geometry, list(range(len(ranking))), (lo, hi))
                geometry.set(ylim=(len(ranking)-0.5, -0.5), xticks=[frequency[a], frequency[b-1]])
                geometry.set_title(f"R{j+1}: {frequency[a]}â€“{frequency[b-1]} Hz", fontsize=6.7, pad=3)
                for c in active:
                    geometry.add_patch(Rectangle((lo, c-0.36), hi-lo, 0.72,
                                                  facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.35))
                    rectangle(geometry, a, b, c, color)
                    painted.append((c, a, b))
                if j:
                    geometry.tick_params(labelleft=False, left=False)
                    geometry.texts[0].set_visible(False)
                d = 0.014
                for y in (0, 1):
                    boundary = 1 if j == 0 else 0
                    geometry.plot((boundary-d, boundary+d), (y-d, y+d),
                                  transform=geometry.transAxes, color=INK, lw=0.7, clip_on=False)
            fig.text(0.84, base-0.039, "Bin-center frequency (Hz)", ha="center", fontsize=7)
            feature_box(fig, base, "spectral5 / L2", len(dictionary),
                        "4 channels Ã— 2 windows Ã— 5 descriptors")

        expected_blocks = {(row["channel_index"], *row["bins"]) for row in dictionary}
        assert len(painted) == len(set(painted)) and set(painted) == expected_blocks
        record["painted_measurement_blocks"] = [
            {"channel": c, "bins": [a, b]} for c, a, b in sorted(painted)]
        record["map_matches_measurement_dictionary"] = True
        assert sum(len(bounds) for bounds in equation["channel_intervals"])*5 == len(dictionary)
        print(f"{dataset}: real cohort n={record['cohort_count']}; adopted channels {active}; "
              f"{len(dictionary)} dictionary entries; guidance and measurement maps verified.", flush=True)

    output_dir.mkdir(parents=True, exist_ok=False)
    output = output_dir / "02-spectral-geometries"
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [ax.xaxis.label for ax in fig.axes if ax.get_position().x0 > 0.65 and ax.xaxis.label.get_text()]
    labels += [text for text in fig.texts if text.get_text() == "Bin-center frequency (Hz)"]
    overlaps = sum(label.get_window_extent(renderer).overlaps(box.get_window_extent(renderer))
                   for label in labels for box in fig._sagefd_feature_boxes)
    assert overlaps == 0, "Frequency labels overlap measurement summaries"
    provenance["layout_validation"] = dict(summary_label_overlap_count=int(overlaps),
        figure_inches=[7.2, 6.0], font_sizes_unchanged=True)
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate":None, "ModDate":None})
    fig.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(fig)
    (output_dir / "02-inputs.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print("Figure 2: separate real PSD/IG, proposal rules, VAL selection, and adopted measurement maps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    generate_figure(args.external_root.resolve(strict=True), args.output)
