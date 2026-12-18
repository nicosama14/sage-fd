# Reproducing the paper

The reference outputs in this repository match the submission snapshot recorded in [`manifests/manuscript.json`](../manifests/manuscript.json). Every packaged verification check, table export, and data figure runs offline without external bundles or raw dataset downloads. Use an output directory that does not already exist.

```sh
python scripts/reproduce.py verify
python scripts/reproduce.py all --output outputs/paper-local
python scripts/verify.py
python scripts/select_model.py
python scripts/predict.py --dataset MD-CF
python scripts/evaluate.py
python -m unittest discover -s tests -v
```

`scripts/reproduce.py verify` validates every sealed file against [`manifests/release-integrity.json`](../manifests/release-integrity.json). `scripts/reproduce.py all` rescores the released out-of-fold predictions for Tables VI–VIII and XIV, recomputes the paired intervals for Table VIII, verifies the exact decision audits, exports the table summaries described below, and regenerates Figs. 2–6.

## Artifact map

The reference TeX fragments under [`evidence/reference/tables/`](../evidence/reference/tables/) and PDF figures under [`evidence/reference/figures/`](../evidence/reference/figures/) correspond directly to the manuscript.

| Table | Reference | Self-contained verification and regeneration |
| --- | --- | --- |
| I | [Literature positioning](../evidence/reference/tables/01-literature-positioning.tex) | Author synthesis. |
| II | [Datasets and reference holdout](../evidence/reference/tables/02-datasets.tex) | Signal settings in [`manifests/data.json`](../manifests/data.json) and the adopted acquisition roles in the `reference_holdout` column of [`evidence/splits/`](../evidence/splits/). |
| III | [Reference-holdout systems](../evidence/reference/tables/03-system-comparison.tex) | `reproduce.py tables` exports all system rows and verifies selected SAGE-FD confusion matrices; `evaluate.py` replays validation and test predictions; `studies/reference_holdout/run.py` retrains from a prepared native PSD corpus. |
| IV | [MD-CF coverage ablation](../evidence/reference/tables/04-coverage-ablation.tex) | `reproduce.py tables` exports all six ablation rows from [`evidence/reference-holdout/results/table4_md_cf.json`](../evidence/reference-holdout/results/table4_md_cf.json); retrained by `studies/reference_holdout/run.py`. |
| V | [KAIST matched controls](../evidence/reference/tables/05-matched-controls.tex) | `reproduce.py tables` exports all matched controls from [`evidence/reference-holdout/results/table5_kaist.json`](../evidence/reference-holdout/results/table5_kaist.json); retrained by `studies/reference_holdout/run.py`. |
| VI | [Repeated construction](../evidence/reference/tables/06-repeated-construction.tex) | `reproduce.py tables` rescores the 18-fold out-of-fold predictions for MD-CF ([`evidence/md-repeated/`](../evidence/md-repeated/)) and KAIST ([`evidence/crossdataset/`](../evidence/crossdataset/)). |
| VII | [Channel and band selection](../evidence/reference/tables/07-repeated-channels.tex) | `reproduce.py tables` rescores the 18-fold MAFAULDA channel-budget and joint-selection out-of-fold predictions in [`evidence/crossdataset/`](../evidence/crossdataset/). |
| VIII | [Full-coverage and L1 baselines](../evidence/reference/tables/08-additional-baselines.tex) | `reproduce.py tables` recomputes Macro-F1, paired acquisition bootstrap intervals, and 54-fold $L_1$ diagnostics from [`evidence/table8/`](../evidence/table8/); retrained from raw data by `studies/table8/run.py`. |
| IX | [Adaptive policy](../evidence/reference/tables/09-adaptive-replay.tex) | `reproduce.py tables` verifies per-repetition means, feature budgets, and guided-fold counts across all 45 folds from [`evidence/derived/adaptive-replay.json`](../evidence/derived/adaptive-replay.json). |
| X | [MD-CF excluded speeds](../evidence/reference/tables/10-excluded-speeds.tex) | `reproduce.py tables` exports per-speed and pooled Macro-F1 from [`evidence/condition-transfer/table-10-11-scores.json`](../evidence/condition-transfer/table-10-11-scores.json). |
| XI | [KAIST excluded loads](../evidence/reference/tables/11-matched-loads.tex) | `reproduce.py tables` exports per-load and pooled Macro-F1 from [`evidence/condition-transfer/table-10-11-scores.json`](../evidence/condition-transfer/table-10-11-scores.json). |
| XII | [KAIST spectral shift](../evidence/reference/tables/12-spectral-shift.tex) | `reproduce.py tables` checks unshifted and worst-case Macro-F1 across six repetitions and five shift levels from [`evidence/derived/spectral-shift.json`](../evidence/derived/spectral-shift.json). |
| XIII | [KAIST protocols](../evidence/reference/tables/13-kaist-protocol-summary.tex) | Cross-protocol summary derived from Tables V, VI, XI, and XII. |
| XIV | [CWRU shared comparison](../evidence/reference/tables/14-cwru-shared.tex) | `reproduce.py tables` rescores all six pipelines from [`evidence/cwru/oof.npz`](../evidence/cwru/oof.npz); retrained from raw CWRU `.mat` files by `studies/cwru/run.py`. |
| XV | [Latency and memory](../evidence/reference/tables/15-compact-cost.tex) | `reproduce.py tables` exports single-thread CPU latencies, coefficient bytes, and workspace KiB from [`evidence/derived/compact-cost.json`](../evidence/derived/compact-cost.json) and reference latencies from [`evidence/reference-holdout/results/reference_latency.json`](../evidence/reference-holdout/results/reference_latency.json). |
| XVI | [Decision audit](../evidence/reference/tables/16-decision-audit.tex) | `reproduce.py tables` replays all 21 audited test decisions across MAFAULDA, MD-CF, and KAIST to `1e-12` log-odds tolerance; `reproduce.py figures` emits the nine-row LaTeX fragment `16-decision-audit-rows.tex`. |
| XVII | [Physical decision audit](../evidence/reference/tables/17-physical-worked.tex) | `reproduce.py tables` verifies all five Point 1 descriptors (`[24, 86]` Hz) and exact log-odds contributions from [`evidence/reference-holdout/results/table17_physical.json`](../evidence/reference-holdout/results/table17_physical.json). |

| Figure | Reference | Self-contained regeneration |
| --- | --- | --- |
| 1 | [Framework](../evidence/reference/figures/01-framework.pdf) | Editable schematic slide in [`evidence/figure-data/01-framework.pptx`](../evidence/figure-data/01-framework.pptx). |
| 2 | [Spectra and guidance](../evidence/reference/figures/02-spectral-geometries.pdf) | `reproduce.py figures` (or `scripts/generate_fig2.py`) draws all three datasets from [`evidence/reference-holdout/`](../evidence/reference-holdout/). |
| 3 | [Extraction-boundary curves](../evidence/reference/figures/03-boundary-robustness.pdf) | `reproduce.py figures` (or `scripts/generate_fig3.py`) plots all five boundary-shift curves on the KAIST reference holdout. |
| 4 | [Feature-budget curves](../evidence/reference/figures/04-feature-budget.pdf) | `reproduce.py figures` plots the nine-fold MD-CF budget sweep from [`evidence/figure-data/md-cf-curves.json`](../evidence/figure-data/md-cf-curves.json). |
| 5 | [Excluded-speed curves](../evidence/reference/figures/05-excluded-speed.pdf) | `reproduce.py figures` plots the six excluded-speed points from [`evidence/figure-data/md-cf-curves.json`](../evidence/figure-data/md-cf-curves.json). |
| 6 | [Additive decision audits](../evidence/reference/figures/06-decision-audits.pdf) | `reproduce.py figures` (or `scripts/generate_decision_audits.py`) checks all 21 cases and plots the three representative audit waterfalls. |

## Self-contained inference and selection checks

All core CLI entry points default to the packaged [`evidence/reference-holdout/`](../evidence/reference-holdout/) bundle (and also accept `--external-root` or `SAGEFD_ARTIFACTS` to inspect a freshly retrained output directory):

```sh
python scripts/verify.py
python scripts/select_model.py
python scripts/predict.py --dataset MD-CF
python scripts/evaluate.py
```

For `predict.py --waveforms`, provide an `.npz` file containing one native second per active channel under keys `wave_0`, `wave_1`, etc.

## Retraining from raw public vibration datasets

Obtain the raw recordings from the providers listed in [Data and partitions](DATA.md). Install PyTorch with CUDA support (tested with PyTorch 2.13.0 / CUDA 13.0, NumPy 2.3.5, SciPy 1.18.0, and scikit-learn 1.7.2) and the optional construction dependencies (`python -m pip install ".[construction]"`).

### 1. Reference holdouts, ablations, audits, and reference latency (Tables III–V, XVI–XVII, Figs. 2, 3, 6)

Pass a prepared native PSD corpus to `--source-root`. Its `data/prepared/<dataset>/` directories contain the dataset settings, acquisition and split manifests, and per-acquisition PSD files. The offline checks above use the released evidence bundle directly.

```sh
python studies/reference_holdout/run.py \
  --source-root /path/to/prepared-corpus \
  --output outputs/reference-holdout-retrained
```

The runner uses the released reference roles, trains the three teacher CNN seeds (`1732`–`1734`), extracts `TRAIN`-only Integrated Gradients profiles, and selects configurations using `VAL`. It evaluates the ablations and boundary recipes and writes the decision audits. The MD-CF validation and test roles were reconstructed from archived outcomes. The optional `--raw-mafaulda`, `--raw-md-cf`, and `--raw-kaist` arguments enable single-thread waveform-to-probability timing. The runner checks the raw timing inputs against the released acquisition hashes.

### 2. Full-coverage spacing and $L_1$ baselines (Table VIII)

```sh
python studies/table8/run.py spot-check --kaist /path/to/KAIST --output outputs/table8
python studies/table8/run.py all \
  --kaist /path/to/KAIST \
  --md-cf /path/to/MD-CF \
  --mafaulda /path/to/MAFAULDA \
  --output outputs/table8
python studies/table8/run.py verify-refit --output outputs/table8
```

### 3. CWRU shared pipeline comparison (Table XIV)

```sh
python studies/cwru/run.py --raw-root /path/to/CWRU --output outputs/cwru --prepare-only
python studies/cwru/run.py --raw-root /path/to/CWRU --output outputs/cwru
```

The `--prepare-only` check validates every source `.mat` drive-end signal SHA-256 and exact-signal alias grouping in [`evidence/cwru/inputs.json`](../evidence/cwru/inputs.json) before training both pipelines across the three acquisition-grouped folds.
