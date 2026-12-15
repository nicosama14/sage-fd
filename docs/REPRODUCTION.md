# Reproducing the paper

The reference numbers below follow the dated [manuscript manifest](../manifests/manuscript.json). Its SHA-256 identifies the exact submission-preparation snapshot. Use an output directory that does not already exist.

```sh
python scripts/reproduce.py verify
python scripts/reproduce.py tables --output outputs/tables
python scripts/reproduce.py figures --output outputs/figures
python -m unittest discover -s tests -v
```

The table command checks scores against the sealed full-precision expectations. Table VIII uses the winning class indices from the original probability tensors. Those indices are sufficient for the reported per-class and macro F1, the physical-acquisition bootstrap and the Table VIII comparisons. The L1 medians and count of folds at the weakest penalty come from the 54 locked per-fold selections. The result retains the limitation at the penalty grid boundary.

The figure command redraws Fig. 3 from the refitted KAIST results and uses archived unrounded values for the feature-budget and excluded-speed plots. Rendering may vary with the installed fonts and plotting backend. The reference directory contains the PDF files inserted into the manuscript.

## Artifact map

The linked TeX fragments preserve the displayed table rows, notes and rounding for this snapshot. They are reference material and require the indicated evidence for an independent calculation. Input datasets and seeds are covered in the [data guide](DATA.md) and [protocol](PROTOCOL.md).

| Table | Reference | Regeneration or additional input |
| --- | --- | --- |
| I | [Literature positioning](../evidence/reference/tables/01-literature-positioning.tex) | Author synthesis. |
| II | [Datasets and reference holdout](../evidence/reference/tables/02-datasets.tex) | Role counts and settings in [data.json](../manifests/data.json). KAIST roles are recovered from recorded identities. MD-CF has one outcome-compatible role assignment and the complete MAFAULDA holdout remains historical. |
| III | [Reference-holdout systems](../evidence/reference/tables/03-system-comparison.tex) | `reproduce.py tables` recomputes the three selected SAGE-FD entries from their confusion counts. `evaluate.py` replays the selected models with the external corpus. Comparative rows require the frozen baseline predictions. |
| IV | [MD-CF coverage ablation](../evidence/reference/tables/04-coverage-ablation.tex) | Expected experimental results. Requires ablation designs, classifiers and predictions. |
| V | [KAIST matched controls](../evidence/reference/tables/05-matched-controls.tex) | The IG, ANOVA filter, ANOVA wrapper and joint ridge rows were recovered or refitted on the verified holdout. See the [control checks](../evidence/kaist-holdout/controls.json). The [profile-control refits](../evidence/kaist-holdout/profile-control-refit.json) give the measured differences from the archived Fisher, magnitude and permuted-IG rows. The original random-IG control still needs its frozen definition and profile. |
| VI | [Repeated construction](../evidence/reference/tables/06-repeated-construction.tex) | MD-CF repeated 9 reference-sized holdouts and 18 grouped CV folds. KAIST repeated all 18 grouped CV folds. The [MD-CF](../evidence/md-repeated/table-6-md-cf.json) and [KAIST](../evidence/crossdataset/refit-comparison.json) comparisons report measured deviations. `reproduce.py tables` rescores the refitted out-of-fold predictions. |
| VII | [Channel and band selection](../evidence/reference/tables/07-repeated-channels.tex) | All 18 MAFAULDA grouped CV folds were retrained and audited. `reproduce.py tables` restores the channel-budget and joint-selection scores from the new OOF winning labels. The [comparison](../evidence/crossdataset/refit-comparison.json) records the differences. |
| VIII | [Full-coverage and L1 baselines](../evidence/reference/tables/08-additional-baselines.tex) | `reproduce.py tables` recalculates scores, paired intervals, class F1 and the L1 fold diagnostics from the released exports. |
| IX | [Adaptive policy](../evidence/reference/tables/09-adaptive-replay.tex) | The two-stage rule was rerun in all 45 folds. All displayed scores, feature budgets and guided-fold counts matched. `reproduce.py tables` checks the means against the [per-repetition scores and selections](../evidence/derived/adaptive-replay.json). |
| X | [MD-CF excluded speeds](../evidence/reference/tables/10-excluded-speeds.tex) | The per-speed scores are available unrounded in [plotting values](../evidence/figure-data/md-cf-curves.json). The re-run covered all 66 groups. [Comparison](../evidence/condition-transfer/refit-comparison.json) includes differences from the archived table. |
| XI | [KAIST excluded loads](../evidence/reference/tables/11-matched-loads.tex) | The re-run covered all 45 groups. [Comparison](../evidence/condition-transfer/refit-comparison.json) includes differences from the archived table. |
| XII | [KAIST spectral shift](../evidence/reference/tables/12-spectral-shift.tex) | `reproduce.py tables` checks the zero-shift and worst-shift values from six repetitions. The full [42-decision run](../evidence/derived/spectral-shift.json) includes the paired acquisition intervals. The lower limit for IG versus fixed Ridge windows moved from −0.10 to +0.03 percentage points in the refit. |
| XIII | [KAIST protocols](../evidence/reference/tables/13-kaist-protocol-summary.tex) | Cross-protocol derived summary; see Tables V, VI, XI and XII. |
| XIV | [CWRU shared comparison](../evidence/reference/tables/14-cwru-shared.tex) | The shared groups and aliases were reconstructed and both pipelines were retrained. All six scores matched the table at its displayed precision. Use `reproduce.py tables` to rescore the predictions or run the [CWRU training protocol](#cwru-retraining). |
| XV | [Latency and memory](../evidence/reference/tables/15-compact-cost.tex) | The original single-thread waveform-to-probability protocol was rerun. The [benchmark record](../evidence/derived/compact-cost.json) includes new latencies and measured workspace. All rows recovered their exact coefficient and intercept footprints. Wall-clock values depend on the execution environment. |
| XVI | [Decision audit](../evidence/reference/tables/16-decision-audit.tex) | `reproduce.py tables` verifies six MD-CF and KAIST decision contrasts. Two observation identities were recovered from unique matches to their printed margins and dominant terms. The full renderer, `generate_decision_audits.py`, also needs the original MAFAULDA case inputs. |
| XVII | [Physical decision audit](../evidence/reference/tables/17-physical-worked.tex) | The recovered model and exact observation regenerate the five contributions and reference values with `reproduce.py tables`. See [KAIST reference-holdout refit](#kaist-reference-holdout-refit). |

| Figure | Reference | Regeneration or additional input |
| --- | --- | --- |
| 1 | [Framework](../evidence/reference/figures/01-framework.pdf) | The [editable PowerPoint slide](../evidence/figure-data/01-framework.pptx) is the schematic source. Export the single slide as PDF. |
| 2 | [Spectra and guidance](../evidence/reference/figures/02-spectral-geometries.pdf) | `generate_fig2.py` requires the original TRAIN PSD cohort, adopted models and IG profiles. |
| 3 | [Extraction-boundary curves](../evidence/reference/figures/03-boundary-robustness.pdf) | `reproduce.py figures` redraws the five curves from the refitted IG recipes and ANOVA wrapper. The 13-view SAGE-FD metrics are recomputed by `reproduce.py tables`. |
| 4 | [Feature-budget curves](../evidence/reference/figures/04-feature-budget.pdf) | `reproduce.py figures` draws the nine-fold MD-CF summary from the exact plotting values. |
| 5 | [Excluded-speed curves](../evidence/reference/figures/05-excluded-speed.pdf) | `reproduce.py figures` draws the six excluded-speed series points from the exact plotting values. |
| 6 | [Additive decision audits](../evidence/reference/figures/06-decision-audits.pdf) | `generate_decision_audits.py` checks the fitted contrasts and draws the original representative cases. |

## External artifacts

The files below need to be recovered and distributed separately before full independent reproduction. The [artifact index](../manifests/artifacts.json) gives hashes for the expected reference artifacts; the [data index](../manifests/data.json) also specifies the full frozen PSD checks. The index is a provenance contract, not a download endpoint. A participant who has received the original artifact bundle can point the commands to it with `--external-root` or set `SAGEFD_ARTIFACTS` for the inference and evaluation entry points.

```text
<artifact-root>/
  construction/validation_catalog.json
  construction/guidance/<dataset>/<seed>/
  data/prepared/<dataset>/
  models/<dataset>/{equation.json,settings.json,example_waveforms.npz,...}
  results/predictions/<dataset>/{VAL.npz,TEST.npz}
  results/evidence/{scaling_exposure.json,spectral_baseline.json}
  results/interpretation.json
```

```sh
python scripts/verify.py --external-root /path/to/artifacts
python scripts/select_model.py --external-root /path/to/artifacts
python scripts/predict.py --external-root /path/to/artifacts --dataset MD-CF
python scripts/evaluate.py --external-root /path/to/artifacts
python scripts/evaluate.py --external-root /path/to/artifacts --native
python scripts/generate_fig2.py --external-root /path/to/artifacts --output outputs/fig02
python scripts/generate_fig3.py --external-root /path/to/artifacts --output outputs/fig03
python scripts/generate_decision_audits.py --external-root /path/to/artifacts --output outputs/fig06
```

For Fig. 3, archived predictions may be provided under a second artifact root using `--archive-root`; the script uses the relative `results/` paths and verifies the source hashes. For `predict.py --waveforms`, provide an NPZ with one native second per active channel and keys `wave_0`, `wave_1`, etc. The numerical prediction replay uses a maximum probability error of `1e-10`.

To reconstruct one reference candidate, install the optional construction dependencies with `python -m pip install ".[construction]"`, use a candidate ID from the original catalog and a new output directory outside this checkout and the frozen inputs.

```sh
python scripts/fit.py --external-root /path/to/artifacts --dataset MD-CF \
  --candidate MD-CF-micro5-P4-guide1733-C10 --output /path/to/new-md-cf-fit
```

The rebuild has independent checks for Table VIII, Table XIV, the KAIST holdout and the spectral inputs to Fig. 2. The historical guide checkpoints, some reference-holdout controls and the MAFAULDA reference roles are still required for a complete independent replay. The repeated reruns, stress comparisons and condition-transfer checks retain their measured differences from the manuscript. The 95% interval against fixed Ridge windows is sensitive to the refit. The six- and two-channel latency measurements preserve the original ordering.

## CWRU retraining

The [recording manifest](../evidence/cwru/inputs.json) lists the provider MAT file number, drive-end variable, expected native signal digest and the exact roles of each group. Obtain the numbered MAT files from the [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file) and put them in one directory. The loader also accepts the hash-equivalent normalized `*_DEonly.mat` files under the manifest's prepared path. Exact-signal aliases share a single acquisition ID and enter the same role.

Use a CUDA-enabled PyTorch build compatible with the local GPU. The tested setup used PyTorch 2.13.0 with CUDA 13.0, SciPy 1.18.0, NumPy 2.3.5 and scikit-learn 1.7.2. Install PyTorch using the [PyTorch installer instructions](https://pytorch.org/get-started/locally/) and install the remaining dependencies.

```sh
python -m pip install -r requirements.txt
python -m pip install "scikit-learn==1.7.2"
python studies/cwru/run.py --raw-root /path/to/CWRU --output outputs/cwru --prepare-only
python studies/cwru/run.py --raw-root /path/to/CWRU --output outputs/cwru
```

The first command for the study checks source identity and fold membership. The training command fits the image teachers, the native spectral teachers, and the selected feature models from the stated TRAIN/VAL assignments, then produces `table14.json`. The [validation record](../evidence/cwru/comparison.json) reports the original and new values. The numerical replay from a clean candidate was verified with the normalized MAT inputs. Numbered provider MAT files pass through the same signal-identity guard.


## Full-coverage baseline retraining

The 54-fold refit produced identical saved probabilities for the Table VIII band methods and the final L1 grid in all three datasets. The [refit validation](../evidence/table8/refit-validation.json) records the original and regenerated checksums and probability differences. The portable runner accepts the source directories described in [Data and partitions](DATA.md) and checks each recording against the release manifest. Point the MAFAULDA option to the extracted source root containing the fault-category directories, including the retained underhang and overhang records. Point MD-CF to the extracted root containing `BearingType_DeepGrooveBall`, and KAIST to the directory containing the native MAT files.

```sh
python -m pip install "scikit-learn==1.7.2"
python studies/table8/run.py spot-check --kaist /path/to/kaist --output outputs/table8
python studies/table8/run.py all --kaist /path/to/kaist --md-cf /path/to/md-cf --mafaulda /path/to/mafaulda --output outputs/table8
```

The public command was run with all 1,286 original recordings. It applies the original grouped TRAIN/VAL selections and both extensions to the L1 grid, then checks every out-of-fold class and all 54 L1 selections. To verify an existing refit, run `python studies/table8/run.py verify-refit --output outputs/table8`. The command needs the raw corpora and scratch space. The archived predictions can be rescored with the short path at the top of this guide.

## KAIST reference-holdout refit

The [role record](../evidence/kaist-holdout/recovered_roles.json) uses the archived original TRAIN cohort and published-source TEST list. This identifies all 45 roles and exactly matches the archived acquisition and per-class observation counts. Refit the four boundary recipes with the frozen 40-feature design and compare all 13 views and two original case margins.

```sh
python studies/table8/run.py prepare --kaist /path/to/kaist --output outputs/table8
python studies/kaist_holdout/run.py --prepared-kaist outputs/table8/base/KAIST --output outputs/kaist-holdout
```

The nominated model reproduces the original 94.9932% nominal and 89.2156% minimum TEST entries and the original TEST confusion matrix. The reconstructed linear equation and the observed case features are in [KAIST holdout evidence](../evidence/kaist-holdout). The archive includes refitted ANOVA and ridge comparisons, the four recipe curves and the decision-audit inputs. The separately [refitted teacher CNNs](../evidence/kaist-holdout/teacher-refit-comparison.json) produced different metrics from the historic checkpoints.

## MD-CF reference evidence

The Fig. 2 cohort identifies all 44 original TRAIN acquisitions. The frozen geometry and regularization reproduce the two archived log-odds examples. The [P4 comparison](../evidence/md-reference/p4-refit-summary.json) identifies a single VAL/TEST allocation compatible with archived confusion and conventional-baseline scores. It is an outcome-assisted recovery and has no original manifest hash match. The `spectral5` P4 results provide an additional cross-check that was not used in the role inference. This evidence complements the independently reconstructed repeated and condition-exclusion tests.

```sh
python studies/table8/run.py prepare --md-cf /path/to/md-cf --output outputs/table8
python studies/md_reference/run.py --prepared-md-cf outputs/table8/native/MD-CF --output outputs/md-reference
```

The refit verifies the VAL and TEST confusion matrices for both P4 families and the two reference decision contrasts. The [reference CNN refit](../evidence/md-reference/teacher-refit-comparison.json) produced different metrics from the historic checkpoints. The output retains the role-recovery status and marks the scores used to infer the assignments.

## Training spectra in Fig. 2

Every one of the 149 archived TRAIN observations and all three class-balanced mean-PSD vectors reproduced their recorded SHA-256. See [input verification](../evidence/figure-data/cohort-mean-psd.json) and [linear mean PSD vectors](../evidence/figure-data/cohort-mean-psd.npz). The original full IG profiles are still needed to retrace the other panels from source.
