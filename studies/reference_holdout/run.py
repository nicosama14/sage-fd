"""Unified reference-holdout evaluation and CPU timing benchmark.

Reads the frozen `reference_holdout` column from `evidence/splits/{mafaulda,md-cf,kaist}.csv`,
orders observations canonically by `(acquisition_id, segment_index)` (independent of
storage layout), trains or verifies the three teacher CNNs (seeds 1732-1734) and
untrained random-CNN controls strictly on TRAIN, selects SAGE-FD and baseline models
on VAL (`TEST_accessed_during_selection = False`), evaluates TEST once, exports
self-contained verification artifacts (Tables III-V, XVI-XVII; Figs. 2, 3, 6), and
runs the single-thread pinned-CPU waveform-to-probability latency benchmark.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import ctypes
from itertools import combinations, product
import json
import os
from pathlib import Path
import shutil
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "studies/cwru"), str(ROOT / "studies/table8")]

import numpy as np
from scipy.io import loadmat
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

from common import Corpus, balanced_loss, digest, log, public, read, save, select, sha256, validate_roles
from fresh import ridge_regions
from kaist_baselines import uniform
from neural import (
    GuideCNN,
    discovery_indices,
    guidance,
    integrated_gradients,
    predict as cnn_predict,
    prepare_inputs,
    setup,
    test_inputs,
    train_teacher,
)
from xgsfd.features import mean_features, measurements, variable_dictionary
from xgsfd.guidance import frequency_profile
from xgsfd.metrics import acquisition_weights, score
from xgsfd.model import contrast, probabilities
from xgsfd.regions import channel_subset, coverage_regions, finite_cases, narrow_regions, top_windows
from xgsfd.selection import baseline_select, extend
from xgsfd.signal import native_psd

TEACHER_SEEDS = (1732, 1733, 1734)
C_GRID = (0.1, 1.0, 10.0)
LR_TOL = 1e-7
LR_MAX_ITER = 4000
SPLIT_FILES = {"MAFAULDA": "mafaulda.csv", "MD-CF": "md-cf.csv", "KAIST": "kaist.csv"}
TEACHER_SETTINGS = dict(
    epochs=30,
    patience=8,
    batch_size=32,
    learning_rate=0.001,
    channels=[8, 16, 32],
    frequency_cells=32,
    hidden=64,
    dropout=0.1,
)


def load_reference_split(dataset: str) -> tuple[dict[str, str], dict[str, dict]]:
    path = ROOT / "evidence/splits" / SPLIT_FILES[dataset]
    roles, records = {}, {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            aid = row["acquisition_id"]
            roles[aid] = row["reference_holdout"]
            records[aid] = row
    return roles, records


def canonical_corpus(source_root: Path, output_root: Path, dataset: str) -> Corpus:
    corpus = Corpus({"source_root": str(source_root), "output_root": str(output_root)}, dataset)
    q = corpus.mean_psd()
    order = sorted(
        range(len(corpus.samples)),
        key=lambda i: (corpus.samples[i]["acquisition_id"], corpus.samples[i]["segment_index"]),
    )
    original_sig = corpus.signature
    corpus.samples = [corpus.samples[i] for i in order]
    corpus.labels = corpus.labels[order]
    corpus.q = np.asarray(q[order])
    corpus.signature = digest(
        dict(
            manifest_signature=original_sig,
            mode="acquisition_then_second",
            ordered_ids=[row["sample_id"] for row in corpus.samples],
        )
    )
    return corpus


def fit_grid_converged(corpus: Corpus, roles: dict[str, str], features: np.ndarray, recipe: str, cs, identifier: str):
    train = corpus.indices(roles, "TRAIN")
    val = corpus.indices(roles, "VAL")
    n1, a1 = recipe[1] == "1", recipe[3] == "1"
    scaling = features[:, train].reshape(-1, features.shape[-1]) if n1 else features[0, train]
    mean, std = scaling.mean(0), scaling.std(0)
    std = np.where(std < 1e-6, 1.0, std)
    x = features[:, train].reshape(-1, features.shape[-1]) if a1 else features[0, train]
    views = len(features) if a1 else 1
    y = np.tile(corpus.labels[train], views)
    weights = np.tile(acquisition_weights(corpus.role_samples(train, "TRAIN")) / views, views)
    if not np.isclose(weights.sum(), len(train)):
        raise ValueError("Physical-observation weight was not conserved")
    xs = (x - mean) / std
    x_val = (features[:, val] - mean) / std
    y_val = corpus.labels[val]
    val_samples = corpus.role_samples(val, "VAL")
    rows = []
    for c in cs:
        began = time.perf_counter()
        model = LogisticRegression(C=c, solver="lbfgs", max_iter=LR_MAX_ITER, tol=LR_TOL)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(xs, y, sample_weight=weights)
        failures = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
        if failures or np.any(model.n_iter_ >= LR_MAX_ITER):
            raise RuntimeError(f"{identifier}: logistic fit failed to converge: {failures}")
        p = probabilities(x_val @ model.coef_.T + model.intercept_)
        metrics = [score(y_val, case) for case in p]
        losses = [balanced_loss(y_val, case, val_samples) for case in p]
        rows.append(
            dict(
                id=identifier,
                recipe=recipe,
                C=float(c),
                VAL=metrics[0]["macro_f1"],
                VAL_worst=min(v["macro_f1"] for v in metrics),
                VAL_logloss=max(losses),
                VAL_nominal_logloss=losses[0],
                dimension=int(features.shape[-1]),
                training_views=int(views),
                evaluation_views=int(len(features)),
                iterations=int(model.n_iter_.max()),
                fit_seconds=time.perf_counter() - began,
                model=model,
                mean=mean,
                std=std,
            )
        )
    return rows


def random_cnn_guidance(corpus: Corpus, roles: dict[str, str], inputs: dict, seed: int, input_dir: Path, destination: Path) -> dict:
    stamp = destination / "guidance.json"
    if stamp.exists():
        with np.load(destination / "profiles.npz") as z:
            return {k: z[k].copy() for k in z.files}
    destination.mkdir(parents=True, exist_ok=True)
    setup(seed + 10000, threads=4)
    model = GuideCNN(len(corpus.settings["channels"]), len(corpus.settings["labels"]), TEACHER_SETTINGS).cuda()
    model.eval()
    torch.save(dict(model=model.state_dict(), seed=seed + 10000, untrained=True), destination / "initial.pt")
    train = corpus.indices(roles, "TRAIN")
    selected = discovery_indices(corpus, roles)
    values = np.array(inputs["TRAIN"][selected])
    labels = corpus.labels[train[selected]]
    with np.load(Path(input_dir) / "normalizer.npz") as z:
        baseline = z["baseline"].copy()
    K = len(corpus.settings["labels"])
    for nodes in (64, 128, 256, 512):
        attrs, errors, diffs = [], [], []
        for first in range(0, len(values), 2):
            a, e, d = integrated_gradients(
                model,
                torch.from_numpy(values[first : first + 2]).cuda(),
                torch.from_numpy(baseline[None]).cuda(),
                torch.from_numpy(labels[first : first + 2]).cuda(),
                nodes,
            )
            attrs.append(a)
            errors.extend(e)
            diffs.extend(d)
        attr = np.concatenate(attrs)
        err, diff = np.abs(errors), np.abs(diffs)
        small = diff < 1e-3
        rel = err[~small] / diff[~small] if (~small).any() else np.zeros(1)
        med, p95 = float(np.median(rel)), float(np.quantile(rel, 0.95))
        smax = float(err[small].max()) if small.any() else 0.0
        if (med <= 0.01 and p95 <= 0.05 and smax <= 1e-5) or nodes == 512:
            break
    positive = np.stack([np.maximum(attr[labels == k], 0).sum(-1).mean(0) for k in range(K)])
    absolute = np.stack([np.abs(attr[labels == k]).sum((2, 3)).mean(0) for k in range(K)])
    ig_freq = frequency_profile(positive)
    ig_ch = (absolute / np.maximum(absolute.sum(1, keepdims=True), 1e-30)).mean(0)
    profiles = dict(IG=ig_freq, IG_channels=ig_ch)
    np.savez_compressed(destination / "profiles.npz", **profiles)
    np.savez_compressed(destination / "details.npz", positive=positive, absolute=absolute)
    save(stamp, dict(seed=seed + 10000, nodes=nodes, relative_median=med, relative_p95=p95, small_absolute_max=smax))
    del model
    torch.cuda.empty_cache()
    return profiles


def anova_scores(corpus: Corpus, roles: dict[str, str], width: int = 32) -> tuple[np.ndarray, np.ndarray]:
    train = corpus.indices(roles, "TRAIN")
    q = corpus.mean_psd()
    y = corpus.labels[train]
    w = acquisition_weights(corpus.role_samples(train, "TRAIN"))
    K = len(corpus.settings["labels"])
    C = q.shape[1]
    F = q.shape[2]
    windows = [[a, a + width] for a in range(F - width + 1)]
    win_scores = np.zeros(len(windows), dtype=np.float64)
    ch_totals = np.zeros(C, dtype=np.float64)
    for first in range(0, len(windows), 256):
        w_sub = windows[first : first + 256]
        per_ch = [mean_features(q[train, ch], w_sub, "spectral5") for ch in range(C)]
        feats = np.concatenate(per_ch, axis=-1)
        c_means = np.stack([np.average(feats[y == k], axis=0, weights=w[y == k]) for k in range(K)])
        g_mean = c_means.mean(axis=0)
        between = ((c_means - g_mean) ** 2).mean(axis=0)
        sec_mom = np.stack([np.average(feats[y == k] ** 2, axis=0, weights=w[y == k]) for k in range(K)]).mean(axis=0)
        tot_var = np.maximum(sec_mom - g_mean ** 2, 0.0)
        eta2 = np.where(tot_var < 1e-12, 0.0, np.clip(between / np.maximum(tot_var, 1e-12), 0.0, 1.0))
        win_scores[first : first + len(w_sub)] = eta2.mean(axis=-1)
        ch_totals += eta2.reshape(len(w_sub), C, 5).mean(axis=-1).sum(axis=0)
    ch_scores = ch_totals / np.maximum(ch_totals.sum(), 1e-30)
    return win_scores, ch_scores


def fast_anova_pair_wrapper(corpus: Corpus, roles: dict[str, str], top8: list[list[int]]) -> tuple[dict, np.ndarray]:
    """Evaluate all 28 pairs of top-8 ANOVA windows by precomputing unique shifted intervals once."""
    C = len(corpus.settings["channels"])
    F = corpus.settings["frequency_bins"]
    q = corpus.mean_psd()
    unique_bounds = sorted(
        {
            (max(0, min(F - (b - a), a + delta)), max(0, min(F - (b - a), a + delta)) + (b - a))
            for a, b in top8
            for delta in (-2, -1, 0, 1, 2)
        }
    )
    lookup = {b: idx for idx, b in enumerate(unique_bounds)}
    b_list = [list(b) for b in unique_bounds]
    ch_blocks = [
        np.concatenate([mean_features(q[first : first + 256, ch], b_list, "spectral5") for first in range(0, len(q), 256)])
        for ch in range(C)
    ]
    pair_rows = []
    pair_bounds = {}
    for idx_p, (w1, w2) in enumerate(combinations(top8, 2)):
        b_pair = sorted([w1, w2])
        geom = [b_pair for _ in range(C)]
        cases = finite_cases(geom, F, True)
        feats = np.stack(
            [
                np.concatenate(
                    [ch_blocks[ch][:, [lookup[tuple(iv)] for iv in case["channel_intervals"][ch]]].reshape(len(q), -1) for ch in range(C)],
                    axis=1,
                )
                for case in cases
            ]
        ).astype(np.float64)
        pid = f"ANOVA_pair_{idx_p}"
        pair_bounds[pid] = geom
        for row in fit_grid_converged(corpus, roles, feats, "N1A1", C_GRID, pid):
            row.update(
                geometry=geom,
                channel_intervals=geom,
                selected_channels=list(range(C)),
                family="spectral5",
                seed=None,
                template="L2",
                neural_dependency=False,
                VAL_max_logloss=row["VAL_logloss"],
                VAL_balanced_logloss=row["VAL_nominal_logloss"],
                mode="narrow_positive",
            )
            pair_rows.append(row)
    winner = select(pair_rows)
    w_geom = pair_bounds[winner["id"]]
    w_cases = finite_cases(w_geom, F, True)
    w_feats = np.stack(
        [
            np.concatenate(
                [ch_blocks[ch][:, [lookup[tuple(iv)] for iv in case["channel_intervals"][ch]]].reshape(len(q), -1) for ch in range(C)],
                axis=1,
            )
            for case in w_cases
        ]
    ).astype(np.float64)
    return winner, w_feats


def eval_linear(corpus: Corpus, roles: dict[str, str], row: dict, features: np.ndarray, destination: Path) -> dict:
    val = corpus.indices(roles, "VAL")
    test = corpus.indices(roles, "TEST")
    model, mean, std = row["model"], row["mean"], row["std"]
    p_val = probabilities(((features[:, val] - mean) / std) @ model.coef_.T + model.intercept_)
    p_test = probabilities(((features[:, test] - mean) / std) @ model.coef_.T + model.intercept_)
    m_val = [score(corpus.labels[val], case) for case in p_val]
    m_test = [score(corpus.labels[test], case) for case in p_test]
    destination.mkdir(parents=True, exist_ok=True)
    cases = finite_cases(row["geometry"], corpus.settings["frequency_bins"], row["mode"] == "narrow_positive")
    case_names = [c["name"] for c in cases]
    np.savez_compressed(
        destination / "VAL_predictions.npz",
        probabilities=p_val,
        case_names=case_names,
        sample_ids=[corpus.samples[i]["sample_id"] for i in val],
        acquisitions=[corpus.samples[i]["acquisition_id"] for i in val],
        labels=corpus.labels[val],
    )
    np.savez_compressed(
        destination / "TEST_predictions.npz",
        probabilities=p_test,
        case_names=case_names,
        sample_ids=[corpus.samples[i]["sample_id"] for i in test],
        acquisitions=[corpus.samples[i]["acquisition_id"] for i in test],
        labels=corpus.labels[test],
    )
    beta = model.coef_ / std
    intercept = model.intercept_ - beta @ mean
    equation = dict(
        dataset=corpus.dataset,
        id=row["id"],
        family=row["family"],
        recipe=row["recipe"],
        C=row["C"],
        guide_seed=row["seed"],
        classes=corpus.settings["labels"],
        channels=corpus.settings["channels"],
        selected_channels=row["selected_channels"],
        channel_intervals=row["geometry"],
        beta=beta.tolist(),
        intercept=intercept.tolist(),
        TRAIN_reference=mean.tolist(),
    )
    save(destination / "equation.json", equation)
    result = dict(
        **public(row),
        VAL_metrics=m_val[0],
        TEST=m_test[0]["macro_f1"],
        TEST_worst=min(m["macro_f1"] for m in m_test),
        TEST_metrics=m_test[0],
        TEST_case_metrics=[dict(name=nm, macro_f1=m["macro_f1"], accuracy=m["accuracy"]) for nm, m in zip(case_names, m_test)],
        equation_sha256=sha256(destination / "equation.json"),
        TEST_predictions_sha256=sha256(destination / "TEST_predictions.npz"),
        VAL_predictions_sha256=sha256(destination / "VAL_predictions.npz"),
    )
    save(destination / "result.json", result)
    return result


def discovery_cohort_psd(corpus: Corpus, roles: dict[str, str]) -> tuple[np.ndarray, dict]:
    train = corpus.indices(roles, "TRAIN")
    sel = discovery_indices(corpus, roles)
    chosen_idx = train[sel]
    q = corpus.mean_psd()
    K = len(corpus.settings["labels"])
    sums = {k: np.zeros(corpus.settings["frequency_bins"], dtype=np.float64) for k in range(K)}
    counts = Counter()
    manifest = []
    for idx in chosen_idx:
        cid = int(corpus.labels[idx])
        counts[cid] += 1
        sums[cid] += q[idx].mean(axis=0)
        manifest.append(
            dict(
                sample_id=corpus.samples[idx]["sample_id"],
                acquisition_id=corpus.samples[idx]["acquisition_id"],
                segment_index=int(corpus.samples[idx]["segment_index"]),
                class_id=cid,
            )
        )
    mean_lin = np.mean([sums[k] / counts[k] for k in range(K)], axis=0)
    rel_db = 10.0 * np.log10(np.maximum(mean_lin / mean_lin.max(), 1e-30))
    info = dict(
        cohort_count=int(len(chosen_idx)),
        class_counts={str(k): int(counts[k]) for k in range(K)},
        relative_PSD_dB_range=[float(rel_db.min()), float(rel_db.max())],
        samples=manifest,
    )
    return mean_lin, info


def build_decision_audits(corpus: Corpus, roles: dict[str, str], features_nom: np.ndarray, equation: dict) -> dict:
    """Select 7 deterministic audited TEST cases (correct per class + marginal errors)."""
    test_idx = corpus.indices(roles, "TEST")
    x_te = features_nom[test_idx]
    y_te = corpus.labels[test_idx]
    beta = np.asarray(equation["beta"], dtype=np.float64)
    intercept = np.asarray(equation["intercept"], dtype=np.float64)
    logits = x_te @ beta.T + intercept
    probs = probabilities(logits)
    preds = probs.argmax(axis=1)
    variables = variable_dictionary(equation["channel_intervals"], equation["family"], corpus.settings["channels"])
    labels = corpus.settings["labels"]
    K = len(labels)

    def make_case(pos: int) -> dict:
        gidx = int(test_idx[pos])
        phi = x_te[pos]
        pred_k = int(preds[pos])
        order_k = np.argsort(-logits[pos])
        rival_k = int(order_k[1])
        c = contrast(phi, equation, pred_k, rival_k)
        terms = []
        for j in np.argsort(-np.abs(c["contributions"])):
            j = int(j)
            v = variables[j]
            terms.append(
                dict(
                    index=j,
                    descriptor=v["descriptor"],
                    channel_index=v["channel_index"],
                    channel_name=v["channel_name"],
                    region=v["region"],
                    bins=v["bins"],
                    mother_bins=v["mother_bins"],
                    centers_Hz=v["centers_Hz"],
                    units=v["units"],
                    measured=float(phi[j]),
                    reference=float(equation["TRAIN_reference"][j]),
                    contribution=float(c["contributions"][j]),
                )
            )
        rebuilt = float(c["base"] + np.asarray(c["contributions"], dtype=np.float64).sum())
        residual = abs(float(c["log_odds"]) - rebuilt)
        return dict(
            sample_id=corpus.samples[gidx]["sample_id"],
            acquisition_id=corpus.samples[gidx]["acquisition_id"],
            segment_index=int(corpus.samples[gidx]["segment_index"]),
            true_class_id=int(y_te[pos]),
            true_class=labels[int(y_te[pos])],
            predicted_class_id=pred_k,
            predicted_class=labels[pred_k],
            rival_class_id=rival_k,
            rival_class=labels[rival_k],
            correct=bool(pred_k == int(y_te[pos])),
            predicted_probability=float(probs[pos, pred_k]),
            rival_probability=float(probs[pos, rival_k]),
            measurements=[float(v) for v in phi],
            contrast=c,
            rebuilt=rebuilt,
            residual=residual,
            top_terms=terms[:5],
            all_terms=terms,
        )

    correct_by_class = {}
    for k in range(K):
        cand = [pos for pos in range(len(test_idx)) if int(y_te[pos]) == k and int(preds[pos]) == k]
        if corpus.dataset == "KAIST" and k == 0:
            # Prefer 4Nm_Normal|second=0 so Table XVI, Fig. 6(c), and Table XVII inspect the exact same observation
            pref = [
                pos
                for pos in cand
                if corpus.samples[int(test_idx[pos])]["acquisition_id"] == "kaist::4Nm_Normal"
                and corpus.samples[int(test_idx[pos])]["segment_index"] == 0
            ]
            if pref:
                correct_by_class[k] = make_case(pref[0])
                continue
        if cand:
            # Pick representative median-margin correct prediction for class k
            margins = [float(logits[pos, int(preds[pos])] - np.sort(logits[pos])[-2]) for pos in cand]
            med = float(np.median(margins))
            pick = min(cand, key=lambda pos: (abs((logits[pos, int(preds[pos])] - np.sort(logits[pos])[-2]) - med), pos))
            correct_by_class[k] = make_case(pick)

    errors = [pos for pos in range(len(test_idx)) if int(preds[pos]) != int(y_te[pos])]
    # Sort errors by smallest positive margin (most borderline / informative marginal errors first), preferring Healthy/Imbalance false alarms
    def err_priority(pos: int):
        margin = float(logits[pos, int(preds[pos])] - np.sort(logits[pos])[-2])
        is_hi = {int(y_te[pos]), int(preds[pos])} == {0, 1}
        return (0 if is_hi else 1, margin, pos)

    errors_sorted = [make_case(pos) for pos in sorted(errors, key=err_priority)]
    selected_7 = []
    # Always include Healthy (0), Imbalance (1), Misalignment (2) correct cases first
    for k in [0, 1, 2] + [kk for kk in range(3, K)]:
        if k in correct_by_class and len(selected_7) < (6 if errors_sorted else 7):
            selected_7.append(correct_by_class[k])
    for ec in errors_sorted:
        if len(selected_7) < 7:
            selected_7.append(ec)
    # If fewer than 7 (e.g. 0 errors), fill with remaining correct cases
    if len(selected_7) < 7:
        used_ids = {c["sample_id"] for c in selected_7}
        for k in range(K):
            if k in correct_by_class and correct_by_class[k]["sample_id"] not in used_ids and len(selected_7) < 7:
                selected_7.append(correct_by_class[k])
                used_ids.add(correct_by_class[k]["sample_id"])
        for pos in range(len(test_idx)):
            if len(selected_7) >= 7:
                break
            sid = corpus.samples[int(test_idx[pos])]["sample_id"]
            if sid not in used_ids:
                selected_7.append(make_case(pos))
                used_ids.add(sid)

    assert len(selected_7) == 7, f"{corpus.dataset}: expected 7 audit cases, got {len(selected_7)}"
    second_cls = "misalignment" if corpus.dataset == "MD-CF" else "imbalance"
    table_3 = [
        next(c for c in selected_7 if c["correct"] and c["true_class"] == "healthy"),
        next(c for c in selected_7 if c["correct"] and c["true_class"] == second_cls),
        next((c for c in selected_7 if not c["correct"]), selected_7[-1]),
    ]
    return dict(
        cases=selected_7,
        table_cases=table_3,
        total_test_errors=len(errors),
        max_residual=float(max(c["residual"] for c in selected_7)),
    )


def load_raw_second(dataset: str, raw_root: Path, rec: dict, second: int, settings: dict) -> np.ndarray:
    path = (raw_root / rec["source_file"]).resolve(strict=True)
    if sha256(path) != rec["sha256"]:
        raise ValueError(f"Raw SHA-256 mismatch for {path}")
    fs = settings["fs_hz"]
    start = second * fs
    if dataset == "MAFAULDA":
        w = np.loadtxt(path, delimiter=",", skiprows=start, max_rows=fs, usecols=range(1, 7), dtype=np.float64).T
    elif dataset == "MD-CF":
        w = np.asarray(loadmat(path, variable_names=["Data"])["Data"][start : start + fs], dtype=np.float64).reshape(1, fs)
    elif dataset == "KAIST":
        sig = loadmat(path, variable_names=["Signal"], simplify_cells=True)["Signal"]["y_values"]["values"]
        w = np.asarray(sig[start : start + fs], dtype=np.float64).T
    else:
        raise ValueError(dataset)
    assert w.shape == (len(settings["channels"]), fs)
    return np.ascontiguousarray(w, dtype=np.float64)


def pin_single_cpu():
    if os.name != "nt":
        return None
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    handle = kernel.GetCurrentProcess()
    avail = ctypes.c_size_t()
    sys_mask = ctypes.c_size_t()
    kernel.GetProcessAffinityMask.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    assert kernel.GetProcessAffinityMask(handle, ctypes.byref(avail), ctypes.byref(sys_mask))
    affinity = 1 << (avail.value.bit_length() - 1)
    assert kernel.SetProcessAffinityMask(handle, affinity)
    return int(affinity)


def benchmark_reference_latency(
    dataset: str,
    corpus: Corpus,
    roles: dict[str, str],
    records: dict[str, dict],
    raw_root: Path,
    equation: dict,
    teacher_ckpt: Path,
    normalizer_npz: Path,
    rounds: int = 7,
    min_round_seconds: float = 0.25,
) -> dict:
    """Single-thread pinned-CPU waveform-to-probability latency for SAGE-FD vs Teacher CNN."""
    affinity = pin_single_cpu()
    torch.set_num_threads(1)
    train_idx = corpus.indices(roles, "TRAIN")
    K = len(corpus.settings["labels"])
    C_all = len(corpus.settings["channels"])
    probes = [next(int(i) for i in train_idx if int(corpus.labels[i]) == k) for k in range(K)]
    waves = []
    for idx in probes:
        s = corpus.samples[idx]
        rec = records[s["acquisition_id"]]
        w = load_raw_second(dataset, raw_root, rec, int(s["segment_index"]), corpus.settings)
        for ch in range(C_all):
            p = native_psd(w[ch], corpus.settings)
            np.testing.assert_allclose(p.astype(np.float64).mean(-1), corpus.mean_psd()[idx, ch], rtol=1e-6, atol=1e-12)
        waves.append(w)

    active_ch = [c for c, b in enumerate(equation["channel_intervals"]) if b]
    beta = np.asarray(equation["beta"], dtype=np.float64)
    bias = np.asarray(equation["intercept"], dtype=np.float64)
    geom = equation["channel_intervals"]
    fam = equation["family"]
    settings = corpus.settings

    with np.load(normalizer_npz) as z:
        ref = z["reference"].astype(np.float32)[:, None, None]
        flr = z["floor"].astype(np.float32)[:, None, None]
        n_mean = z["mean"].astype(np.float32)
        n_std = z["std"].astype(np.float32)

    cnn = GuideCNN(C_all, K, TEACHER_SETTINGS).cpu()
    state = torch.load(teacher_ckpt, map_location="cpu", weights_only=True)
    cnn.load_state_dict(state["model"] if "model" in state else state)
    cnn.eval()

    def sage_op(wave: np.ndarray) -> np.ndarray:
        psd = {c: native_psd(wave[c], settings) for c in active_ch}
        x = measurements(psd, geom, fam)
        return probabilities(beta @ x + bias)

    def cnn_op(wave: np.ndarray) -> np.ndarray:
        psd_all = np.stack([native_psd(wave[c], settings) for c in range(C_all)], axis=0)
        log_psd = (10.0 * np.log10(np.maximum(psd_all, flr) / ref) - n_mean) / n_std
        with torch.no_grad():
            logits = cnn(torch.from_numpy(log_psd[None]))
            return torch.softmax(logits, dim=-1).numpy()[0]

    ops = [("SAGE_FD", sage_op), ("Teacher_CNN", cnn_op)]
    timings = {"SAGE_FD": [], "Teacher_CNN": []}
    with threadpool_limits(limits=1):
        for w in waves:
            for _ in range(4):
                sage_op(w)
                cnn_op(w)
        for r in range(rounds):
            ordered = ops if r % 2 == 0 else ops[::-1]
            for name, fn in ordered:
                calls = 0
                t0 = time.perf_counter_ns()
                c0 = time.process_time_ns()
                while calls < 16 or (time.perf_counter_ns() - t0) / 1e9 < min_round_seconds:
                    fn(waves[(r + calls) % len(waves)])
                    calls += 1
                timings[name].append(
                    dict(
                        calls=calls,
                        wall_ms=(time.perf_counter_ns() - t0) / 1e6 / calls,
                        cpu_ms=(time.process_time_ns() - c0) / 1e6 / calls,
                    )
                )

    return dict(
        dataset=dataset,
        affinity_mask=affinity,
        sage_channels=len(active_ch),
        cnn_channels=C_all,
        probes=[corpus.samples[i]["sample_id"] for i in probes],
        SAGE_FD_median_ms=float(np.median([x["wall_ms"] for x in timings["SAGE_FD"][1:]])),
        SAGE_FD_range_ms=[
            float(min(x["wall_ms"] for x in timings["SAGE_FD"][1:])),
            float(max(x["wall_ms"] for x in timings["SAGE_FD"][1:])),
        ],
        Teacher_CNN_median_ms=float(np.median([x["wall_ms"] for x in timings["Teacher_CNN"][1:]])),
        Teacher_CNN_range_ms=[
            float(min(x["wall_ms"] for x in timings["Teacher_CNN"][1:])),
            float(max(x["wall_ms"] for x in timings["Teacher_CNN"][1:])),
        ],
        rounds=timings,
    )


def run_dataset(
    source_root: Path,
    output_root: Path,
    dataset: str,
    reuse_teacher_dir: Path | None = None,
    raw_root: Path | None = None,
) -> dict:
    out = output_root / dataset
    out.mkdir(parents=True, exist_ok=True)
    roles, records = load_reference_split(dataset)
    corpus = canonical_corpus(source_root, output_root, dataset)
    validate_roles(corpus.parents, roles)
    if (out / "summary.json").is_file():
        return read(out / "summary.json"), corpus, roles, records
    role_counts = Counter(roles.values())
    seg_counts = Counter(roles[s["acquisition_id"]] for s in corpus.samples)
    save(
        out / "roles.json",
        dict(dataset=dataset, acquisition_counts=dict(role_counts), segment_counts=dict(seg_counts), roles=roles),
    )

    input_dir = out / "inputs"
    inputs = prepare_inputs(corpus, roles, input_dir)

    teachers_info, guides, rand_guides, teacher_ckpts = {}, {}, {}, {}
    teacher_models = {}
    for tseed in TEACHER_SEEDS:
        tdir = out / "teachers" / str(tseed)
        if reuse_teacher_dir is not None and (reuse_teacher_dir / str(tseed) / "best.pt").is_file():
            src_t = reuse_teacher_dir / str(tseed)
            tdir.mkdir(parents=True, exist_ok=True)
            for fname in ("best.pt", "complete.json", "curves.json", "identity.json"):
                if (src_t / fname).is_file():
                    shutil.copy2(src_t / fname, tdir / fname)
            shutil.copytree(src_t / "guidance", tdir / "guidance", dirs_exist_ok=True)
            model = GuideCNN(len(corpus.settings["channels"]), len(corpus.settings["labels"]), TEACHER_SETTINGS).cuda()
            ck = torch.load(tdir / "best.pt", map_location="cuda", weights_only=True)
            model.load_state_dict(ck["model"] if "model" in ck else ck)
            model.eval()
            val_idx = corpus.indices(roles, "VAL")
            p_val = cnn_predict(model, inputs["VAL"], TEACHER_SETTINGS["batch_size"])
            m_val = score(corpus.labels[val_idx], p_val)
            gstat = read(tdir / "guidance/guidance.json")
            with np.load(tdir / "guidance/profiles.npz") as z:
                prof = {k: z[k].copy() for k in z.files}
            n_params = sum(p.numel() for p in model.parameters())
            best_ep = ck.get("epoch", read(tdir / "complete.json").get("best_epoch") if (tdir / "complete.json").is_file() else None)
            status = dict(VAL=m_val, parameters=int(n_params), best_epoch=best_ep)
        else:
            model, status = train_teacher(corpus, roles, inputs, tseed, TEACHER_SETTINGS, tdir, threads=4)
            prof, gstat = guidance(corpus, roles, inputs, model, tseed, input_dir, tdir / "guidance")
        rprof = random_cnn_guidance(corpus, roles, inputs, tseed, input_dir, tdir / "random_guidance")
        teachers_info[str(tseed)] = dict(status, guidance=gstat)
        guides[tseed] = prof
        rand_guides[tseed] = rprof
        teacher_models[tseed] = model
        teacher_ckpts[tseed] = tdir / "best.pt"

    C = len(corpus.settings["channels"])
    F = corpus.settings["frequency_bins"]
    bases, extensions = [], []
    feature_lookup = {}

    def fit_and_add(name, bounds, family="spectral5", selected=None, local=False, recipe="N0A0",
                    tseed=None, template=None, dependency=False, pool=None, cs=C_GRID):
        selected = list(range(C)) if selected is None else selected
        geometry = [bounds if ch in selected else [] for ch in range(C)]
        features, _ = corpus.features(geometry, family, local)
        rows = fit_grid_converged(corpus, roles, features, recipe, cs, name)
        for row in rows:
            row.update(
                geometry=geometry,
                channel_intervals=geometry,
                selected_channels=selected,
                family=family,
                seed=tseed,
                template=template or "ext",
                neural_dependency=dependency,
                VAL_max_logloss=row["VAL_logloss"],
                VAL_balanced_logloss=row["VAL_nominal_logloss"],
                mode="narrow_positive" if local else ("sensor_subset" if len(selected) < C else "full_coverage"),
            )
        if pool is not None:
            pool.extend(rows)
        return rows, features

    with threadpool_limits(limits=4):
        for tseed, prof in guides.items():
            for name, n in [("G", 1), ("B2", 2), ("B4", 4)]:
                fit_and_add(f"{name}_{tseed}", uniform(F, n), tseed=tseed, template=name, pool=bases)
            for n in (2, 4):
                fit_and_add(f"power_B{n}_{tseed}", uniform(F, n), family="micro5", tseed=tseed, template=f"B{n}", pool=extensions)
            if teachers_info[str(tseed)]["guidance"]["IG_valid"]:
                for k in (1, 2):
                    if k < C:
                        sub = channel_subset(prof["IG_channels"], k)
                        fit_and_add(f"C{k}_{tseed}", uniform(F, 2), selected=sub, tseed=tseed, template=f"C{k}", dependency=True, pool=bases)
                        fit_and_add(f"power_C{k}_{tseed}", uniform(F, 2), family="micro5", selected=sub, tseed=tseed, template=f"C{k}", dependency=True, pool=extensions)
                for n in (2, 4):
                    b_loc = narrow_regions(prof["IG"], n, 32)
                    fit_and_add(f"L{n}_{tseed}", b_loc, local=True, recipe="N1A1", tseed=tseed, template=f"L{n}", dependency=True, pool=bases)
                    fit_and_add(f"power_L{n}_{tseed}", b_loc, family="micro5", local=True, tseed=tseed, template=f"L{n}", dependency=True, pool=extensions)
                    fit_and_add(f"power_P{n}_{tseed}", coverage_regions(prof["IG"], n), family="micro5", tseed=tseed, template=f"P{n}", dependency=True, pool=extensions)

        ext_selected = [
            min((r for r in extensions if r["id"] == name), key=lambda r: (-r["VAL"], r["C"]))
            for name in sorted({r["id"] for r in extensions})
        ]

        decisions = {}
        for tseed in TEACHER_SEEDS:
            b_inc = baseline_select([r for r in bases if r["seed"] == tseed])
            win, _ = extend(b_inc, [r for r in ext_selected if r["seed"] == tseed])
            decisions[f"SAGE_seed_{tseed}"] = win
        p_inc = baseline_select(bases)
        p_win, p_aud = extend(p_inc, ext_selected)
        decisions["SAGE_portfolio"] = p_win
        decisions["SAGE_stage1_incumbent"] = p_inc

        for name in ("G", "B2", "B4"):
            decisions[f"Uniform_{name}"] = baseline_select([r for r in bases if r["template"] == name])

        a_win, a_ch = anova_scores(corpus, roles, width=32)
        top2_anova = top_windows(a_win, 2, 32)
        top8_anova = top_windows(a_win, 8, 32)
        am_rows, _ = fit_and_add("ANOVA_marginal_L2", top2_anova, local=True, recipe="N1A1", template="L2")
        decisions["ANOVA_marginal"] = select(am_rows)
        aw_win, aw_feats = fast_anova_pair_wrapper(corpus, roles, top8_anova)
        decisions["ANOVA_wrapper"] = aw_win
        feature_lookup[(aw_win["id"], aw_win["recipe"], aw_win["C"])] = aw_feats

        conv_pool = [r for r in bases if r["template"] in ("G", "B2", "B4") and r["seed"] == TEACHER_SEEDS[0]]
        for k in (1, 2):
            if k < C:
                sub_a = channel_subset(a_ch, k)
                r_c, _ = fit_and_add(f"ANOVA_C{k}", uniform(F, 2), selected=sub_a, tseed=1732, template=f"C{k}", dependency=False)
                conv_pool.extend(r_c)
        for n in (2, 4):
            r_l, _ = fit_and_add(f"ANOVA_L{n}", top_windows(a_win, n, 32), local=True, recipe="N1A1", tseed=1732, template=f"L{n}", dependency=False)
            conv_pool.extend(r_l)
        decisions["Adaptive_conventional"] = baseline_select(conv_pool)

        if dataset == "MD-CF":
            ab_seed = p_win["seed"] if p_win["seed"] in TEACHER_SEEDS else TEACHER_SEEDS[0]
            ig_p = guides[ab_seed]["IG"]
            for label, bnds, fam in [
                ("Table4_L4_spectral5", narrow_regions(ig_p, 4, 32), "spectral5"),
                ("Table4_L4_micro5", narrow_regions(ig_p, 4, 32), "micro5"),
                ("Table4_P4_spectral5", coverage_regions(ig_p, 4), "spectral5"),
                ("Table4_P4_micro5", coverage_regions(ig_p, 4), "micro5"),
                ("Table4_InputMag_micro5", coverage_regions(guides[ab_seed]["input_magnitude"], 4), "micro5"),
                ("Table4_Permuted_micro5", coverage_regions(guides[ab_seed]["permuted_IG"], 4), "micro5"),
            ]:
                r_pool, _ = fit_and_add(label, bnds, family=fam, local=False, recipe="N0A0", tseed=ab_seed)
                decisions[label] = min(r_pool, key=lambda r: (-r["VAL"], r["VAL_nominal_logloss"], r["C"]))

        if dataset == "KAIST":
            k_seed = p_win["seed"]
            ig_l2 = narrow_regions(guides[k_seed]["IG"], 2, 32)
            for rec in ("N0A0", "N1A0", "N0A1", "N1A1"):
                r_pool, _ = fit_and_add(f"Factorial_VALC_{rec}", ig_l2, local=True, recipe=rec, tseed=k_seed, template="L2", dependency=True)
                decisions[f"Factorial_VALC_{rec}"] = (
                    min(r_pool, key=lambda r: (-r["VAL"], r["VAL_nominal_logloss"], r["C"]))
                    if rec == "N0A0"
                    else select(r_pool)
                )
                r_c01, _ = fit_and_add(f"Factorial_C01_{rec}", ig_l2, local=True, recipe=rec, tseed=k_seed, template="L2", dependency=True, cs=(0.1,))
                decisions[f"Factorial_C01_{rec}"] = r_c01[0]
            ridge_b = ridge_regions(corpus, roles, out / "ridge")
            for lbl, bnds, rec in [
                ("Table5_Ridge_N1A1", ridge_b, "N1A1"),
                ("Table5_Ridge_N0A0", ridge_b, "N0A0"),
                ("Table5_Fisher_N1A1", narrow_regions(guides[k_seed]["Fisher"], 2, 32), "N1A1"),
                ("Table5_InputMag_N1A1", narrow_regions(guides[k_seed]["input_magnitude"], 2, 32), "N1A1"),
                ("Table5_RandomIG_N1A1", narrow_regions(rand_guides[k_seed]["IG"], 2, 32), "N1A1"),
                ("Table5_PermutedIG_N1A1", narrow_regions(guides[k_seed]["permuted_IG"], 2, 32), "N1A1"),
            ]:
                r_pool, _ = fit_and_add(lbl, bnds, local=True, recipe=rec, tseed=k_seed, template="L2")
                decisions[lbl] = (
                    min(r_pool, key=lambda r: (-r["VAL"], r["VAL_nominal_logloss"], r["C"]))
                    if rec == "N0A0"
                    else select(r_pool)
                )

    # Lock all TRAIN/VAL selections BEFORE touching TEST
    save(
        out / "selection_lock.json",
        dict(
            dataset=dataset,
            roles_sha256=digest(roles),
            TEST_accessed_during_selection=False,
            stage2_audit=p_aud,
            decisions={k: public(v) for k, v in decisions.items()},
        ),
    )

    # Evaluate TEST once
    xt = test_inputs(corpus, roles, input_dir)
    test_idx = corpus.indices(roles, "TEST")
    teacher_results = {}
    for tseed, model in teacher_models.items():
        p_te = cnn_predict(model, xt, TEACHER_SETTINGS["batch_size"])
        m_te = score(corpus.labels[test_idx], p_te)
        teacher_results[str(tseed)] = dict(
            VAL=teachers_info[str(tseed)]["VAL"]["macro_f1"],
            TEST=m_te["macro_f1"],
            parameters=teachers_info[str(tseed)]["parameters"],
            best_epoch=teachers_info[str(tseed)]["best_epoch"],
            IG_valid=teachers_info[str(tseed)]["guidance"]["IG_valid"],
        )
        del model
    torch.cuda.empty_cache()
    best_teacher_seed = min(TEACHER_SEEDS, key=lambda s: (-teacher_results[str(s)]["VAL"], s))

    eval_results = {}
    for name, row in decisions.items():
        key = (row["id"], row["recipe"], row["C"])
        feats = (
            feature_lookup[key]
            if key in feature_lookup
            else corpus.features(row["geometry"], row["family"], row["mode"] == "narrow_positive")[0]
        )
        eval_results[name] = eval_linear(corpus, roles, row, feats, out / "eval" / name)

    # KAIST 25-combination full grid minimum for SAGE_portfolio
    kaist_25_min = None
    physical_worked = None
    if dataset == "KAIST":
        sel_row = decisions["SAGE_portfolio"]
        base_b = sel_row["geometry"][0]
        m, mu, sd = sel_row["model"], sel_row["mean"], sel_row["std"]
        grid_scores = []
        for d0, d1 in product((-2, -1, 0, 1, 2), repeat=2):
            shifted = [
                [max(0, min(F - 32, base_b[0][0] + d0)), max(0, min(F - 32, base_b[0][0] + d0)) + 32],
                [max(0, min(F - 32, base_b[1][0] + d1)), max(0, min(F - 32, base_b[1][0] + d1)) + 32],
            ]
            f_sh, _ = corpus.features([shifted] * C, "spectral5", False)
            p_sh = probabilities(((f_sh[0, test_idx] - mu) / sd) @ m.coef_.T + m.intercept_)
            grid_scores.append(score(corpus.labels[test_idx], p_sh)["macro_f1"])
        kaist_25_min = float(min(grid_scores))

    # Discovery cohort PSD & Fig. 2 export
    mean_lin_psd, cohort_info = discovery_cohort_psd(corpus, roles)
    sel_seed = decisions["SAGE_portfolio"]["seed"]
    fig2_dir = out / "fig2"
    fig2_dir.mkdir(parents=True, exist_ok=True)
    with np.load(out / "teachers" / str(sel_seed) / "guidance/IG_details.npz") as det:
        pos_key = "positive" if "positive" in det.files else "IG_positive_pcc"
        abs_key = "absolute" if "absolute" in det.files else "IG_absolute_class_sensor_mass"
        ig_pos = det[pos_key].copy()
        ig_abs = det[abs_key].copy()
    np.savez_compressed(
        fig2_dir / "fig2_inputs.npz",
        mean_linear_psd=mean_lin_psd,
        IG_frequency=guides[sel_seed]["IG"],
        IG_channels=guides[sel_seed]["IG_channels"],
        IG_positive_pcc=ig_pos,
        IG_absolute_class_sensor_mass=ig_abs,
    )
    save(fig2_dir / "cohort.json", cohort_info)

    # Decision audits (7 per dataset -> 21 across 3 datasets)
    sage_eq = read(out / "eval/SAGE_portfolio/equation.json")
    sage_feats_nom = corpus.features(decisions["SAGE_portfolio"]["geometry"], decisions["SAGE_portfolio"]["family"], False)[0][0]
    audits = build_decision_audits(corpus, roles, sage_feats_nom, sage_eq)
    save(out / "decision_audits.json", audits)

    if dataset == "KAIST":
        # Worked physical example on the selected Healthy test recording (4Nm_Normal), Point 1 (channel 0) lower band
        h_case = next(c for c in audits["table_cases"] if c["correct"] and c["true_class"] == "healthy")
        ch0_low = [t for t in sorted(h_case["all_terms"], key=lambda x: x["index"]) if t["channel_index"] == 0 and t["region"] == 0]
        physical_worked = dict(
            sample_id=h_case["sample_id"],
            acquisition_id=h_case["acquisition_id"],
            segment_index=h_case["segment_index"],
            predicted_class=h_case["predicted_class"],
            rival_class=h_case["rival_class"],
            centers_Hz=ch0_low[0]["centers_Hz"],
            bins=ch0_low[0]["bins"],
            band_sum_log_odds=float(sum(t["contribution"] for t in ch0_low)),
            net_log_odds=float(h_case["contrast"]["log_odds"]),
            base_log_odds=float(h_case["contrast"]["base"]),
            terms=ch0_low,
        )
        save(out / "physical_worked.json", physical_worked)

    summary = dict(
        dataset=dataset,
        acquisition_counts=dict(role_counts),
        segment_counts=dict(seg_counts),
        discovery_count=cohort_info["cohort_count"],
        best_teacher_seed=best_teacher_seed,
        teachers=teacher_results,
        kaist_25_grid_min_percent=round(100 * kaist_25_min, 4) if kaist_25_min is not None else None,
        max_audit_residual=audits["max_residual"],
        latency=None,
        decisions={
            k: dict(
                id=v["id"],
                family=v["family"],
                template=v.get("template"),
                seed=v.get("seed"),
                channels=v["selected_channels"],
                dimension=v["dimension"],
                parameters=len(corpus.settings["labels"]) * (v["dimension"] + 1),
                C=v["C"],
                recipe=v["recipe"],
                geometry=v["geometry"],
                VAL_percent=round(100 * v["VAL"], 4),
                VAL_worst_percent=round(100 * v["VAL_worst"], 4),
                TEST_percent=round(100 * v["TEST"], 4),
                TEST_worst_percent=round(100 * v["TEST_worst"], 4),
            )
            for k, v in eval_results.items()
        },
    )
    save(out / "summary.json", summary)
    return summary, corpus, roles, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Prepared native PSD corpus root")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--datasets", nargs="+", default=["MAFAULDA", "MD-CF", "KAIST"], choices=["MAFAULDA", "MD-CF", "KAIST"])
    parser.add_argument("--reuse-md-kaist-teachers", type=Path, help="Optional verified reference-teachers root for MD-CF and KAIST")
    parser.add_argument("--raw-mafaulda", type=Path, help="Raw MAFAULDA root for CPU latency benchmark")
    parser.add_argument("--raw-md-cf", type=Path, help="Raw MD-CF root for CPU latency benchmark")
    parser.add_argument("--raw-kaist", type=Path, help="Raw KAIST root for CPU latency benchmark")
    args = parser.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw_map = {"MAFAULDA": args.raw_mafaulda, "MD-CF": args.raw_md_cf, "KAIST": args.raw_kaist}
    all_summaries = {}
    bench_queue = []
    for ds in args.datasets:
        t0 = time.perf_counter()
        reuse_dir = None
        if args.reuse_md_kaist_teachers is not None and ds in ("MD-CF", "KAIST"):
            cand = args.reuse_md_kaist_teachers.resolve(strict=True) / ds / "teachers"
            if cand.is_dir():
                reuse_dir = cand
        print(f"\n>>> Running unified reference holdout for {ds}...", flush=True)
        summ, corpus, roles, records = run_dataset(args.source_root.resolve(strict=True), out, ds, reuse_teacher_dir=reuse_dir)
        all_summaries[ds] = summ
        if raw_map[ds] is not None:
            bench_queue.append((ds, corpus, roles, records, raw_map[ds].resolve(strict=True)))
        sel = summ["decisions"]["SAGE_portfolio"]
        bt = summ["teachers"][str(summ["best_teacher_seed"])]
        print(
            f"<<< {ds} fit/eval done in {time.perf_counter()-t0:.1f}s | SAGE: {sel['family']}/{sel['template']} "
            f"ch={sel['channels']} D={sel['dimension']} VAL={sel['VAL_percent']:.2f}/{sel['VAL_worst_percent']:.2f} "
            f"TEST={sel['TEST_percent']:.2f}/{sel['TEST_worst_percent']:.2f} | Teacher({summ['best_teacher_seed']}): "
            f"VAL={100*bt['VAL']:.2f} TEST={100*bt['TEST']:.2f}",
            flush=True,
        )

    for ds, corpus, roles, records, raw_r in bench_queue:
        ds_out = out / ds
        sage_eq = read(ds_out / "eval/SAGE_portfolio/equation.json")
        best_seed = all_summaries[ds]["best_teacher_seed"]
        lat = benchmark_reference_latency(
            dataset=ds,
            corpus=corpus,
            roles=roles,
            records=records,
            raw_root=raw_r,
            equation=sage_eq,
            teacher_ckpt=ds_out / "teachers" / str(best_seed) / "best.pt",
            normalizer_npz=ds_out / "inputs/normalizer.npz",
        )
        save(ds_out / "latency.json", lat)
        all_summaries[ds]["latency"] = lat
        save(ds_out / "summary.json", all_summaries[ds])
        print(
            f"<<< {ds} single-thread CPU latency: SAGE-FD={lat['SAGE_FD_median_ms']:.2f}ms "
            f"Teacher_CNN={lat['Teacher_CNN_median_ms']:.2f}ms",
            flush=True,
        )
    save(out / "all_summaries.json", all_summaries)


if __name__ == "__main__":
    main()
