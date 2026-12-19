# SAGE-FD

[![CI](https://github.com/nicosama14/sage-fd/actions/workflows/ci.yml/badge.svg)](https://github.com/nicosama14/sage-fd/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Manuscript:** *SAGE-FD: Spectral Measurement Design for Auditable Fault Diagnosis in Rotating Machinery* (manuscript prepared for submission)  
**Authors:** Nicolas Salguero España, Mohamed Mohandes, Ali Al-Shaikhi, and Mohammad Waleed Shinwari (King Fahd University of Petroleum and Minerals)

## About

SAGE-FD (*Saliency-Guided Explicit Fault Diagnosis*) uses Integrated Gradients on training vibration spectra to propose candidate sensor channels and frequency intervals, selects spectral coverage and feature families (`spectral5` or `micro5`) through a two-stage validation policy with boundary-perturbed fitting for localized descriptors, and deploys a standalone multinomial logistic classifier. At inference, class scores evaluate directly from physical measurements without running a neural network, decomposing every predicted-versus-rival log-odds contrast into a reference term and one exact signed contribution per measurement.

> **Package naming note:** The core Python library is named `xgsfd` (`src/xgsfd/`) for compatibility with the reference implementation, while the framework and repository are named **SAGE-FD**.

![SAGE-FD overview](docs/assets/framework.png)

## Installation & quick check

Use Python 3.12 or newer. From a fresh checkout, install the pinned dependencies into an isolated environment and run the self-contained demo, verification checks, and unit test suite:

```sh
python -m venv .venv
# Activate .venv for your platform
python -m pip install -r requirements.txt
python scripts/demo.py
python scripts/verify.py
python -m unittest discover -s tests -v
```

## Minimal Python usage

With `src` on `PYTHONPATH` (or after `python -m pip install -e . --no-deps`), any one-second vibration waveform maps to a native power spectral density, explicit measurements, posterior probabilities, and an exact additive log-odds audit:

```python
import numpy as np
from xgsfd.model import contrast, predict
from xgsfd.signal import native_psd

fs = 16000
t = np.arange(fs) / fs
waveform = np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 3500 * t)
settings = dict(fs_hz=fs, min_hz=2, max_hz=7998, frequency_bins=3999)
equation = dict(
    family="micro5",
    channel_intervals=[[[0, 1250]]],
    beta=[[-0.2, 0.1, -0.3, 0.2, -0.1], [0.2, -0.1, 0.3, -0.2, 0.1]],
    intercept=[0.1, -0.1],
    TRAIN_reference=[-80.0, -80.0, -80.0, -80.0, -80.0],
)

psd = native_psd(waveform, settings)
phi, logits, probs = predict({0: psd}, equation)
audit = contrast(phi, equation)  # exact log_odds == audit["reconstructed"]
```

## Included benchmark studies

- **Reference-holdout construction, ablations, and exact audits** ([`studies/reference_holdout/`](studies/reference_holdout/)): end-to-end training of teacher CNNs, Integrated Gradients guidance, two-stage validation selection, MD-CF coverage ablation, KAIST matched controls and boundary-perturbation factorial (`N0A0`/`N1A0`/`N0A1`/`N1A1`), single-thread CPU latency benchmarking, and exact 21-case decision audits across MAFAULDA, MD-CF, and KAIST.
- **Full-coverage spectral spacing and $L_1$ baselines** ([`studies/table8/`](studies/table8/)): 54 acquisition-grouped folds across MAFAULDA, MD-CF, and KAIST comparing uniform bands, logarithmic bands, and full-spectrum $L_1$ logistic regression.
- **Native PSD vs. image-based Grad-CAM on CWRU** ([`studies/cwru/`](studies/cwru/)): shared acquisition-grouped evaluation across 64 physical recording groups comparing 2D RGB STFT/Grad-CAM extraction against native PSD designs at matched parameter budgets.
- **Repeated grouped validation, condition transfer, spectral-shift stress, and deployment cost** ([`scripts/reproduce.py`](scripts/reproduce.py), [`evidence/`](evidence/)): self-contained verification, out-of-fold rescoring, paired acquisition bootstrap checks, latency/memory records, and figure generation.

## Repository structure

```text
sage-fd/
├── src/xgsfd/       # Core PSD, spectral5/micro5 features, selection, and audit library
├── scripts/         # Demo, verification, inference, figure plotting, and replay entrypoints
├── studies/         # End-to-end training runners (reference_holdout, table8, cwru)
├── configs/         # Frozen method configuration (method.json)
├── manifests/       # SHA-256 integrity, data, selection, and manuscript snapshot manifests
├── evidence/        # Reference tables/figures, split CSVs, and self-contained verification data
├── docs/            # Data guide, scientific protocol, reproduction map, and figures
└── tests/           # Unit tests and offline replay smoke tests
```

## Paper reproduction

Reviewers and readers can verify the sealed repository integrity and regenerate all self-contained result tables and data figures without downloading raw datasets:

```sh
python scripts/reproduce.py verify
python scripts/reproduce.py all --output outputs/paper-local
python scripts/select_model.py
python scripts/predict.py --dataset MD-CF
python scripts/evaluate.py
```

| Documentation | Purpose |
| --- | --- |
| [Reproduction guide](docs/REPRODUCTION.md) | Table-by-table and figure-by-figure artifact map and end-to-end retraining commands |
| [Data and partitions](docs/DATA.md) | Dataset providers, signal settings, SHA-256 verification, and grouped split manifests (`evidence/splits/`) |
| [Scientific protocol](docs/PROTOCOL.md) | Native PSD definition, teacher attribution criteria, two-stage selection rules, and audit equations |
| [Manuscript manifest](manifests/manuscript.json) | Snapshot SHA-256 hashes and reference LaTeX exports |

## Scientific scope

Single-split reference holdouts illustrate measurement construction, feature-family ablations, and exact decision audits; comparative generalization claims rest on the repeated acquisition-grouped and excluded-condition evaluations. Attribution guides measurement design and does not by itself establish a physical fault mechanism or a universal accuracy advantage.

## Acknowledgments

This work was supported by the Deanship of Research at King Fahd University of Petroleum and Minerals (KFUPM) under Research Grant CSES2671 and by KFUPM's Interdisciplinary Research Center for Sustainable Energy Systems (IRC-SES) through Project INSE2613.

## Citation and license

Released under the [MIT License](LICENSE). Cite this software using [CITATION.cff](CITATION.cff) and name the exact software release used (release `v1.0.5`; no article DOI has been assigned yet). Raw vibration datasets remain subject to their respective providers' access terms (see [docs/DATA.md](docs/DATA.md)).
