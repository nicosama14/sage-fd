# SAGE-FD

Research code and paper evidence for *SAGE-FD: Spectral Measurement Design for Auditable Fault Diagnosis in Rotating Machinery*.

SAGE-FD uses Integrated Gradients from training data to propose measurements on the native multichannel power spectrum. Validation selects a feature design and a standalone multinomial logistic model. At inference, the model computes class scores directly from the selected measurements, so each predicted-versus-rival log-odds contrast is exactly the sum of a reference term and one signed contribution per measurement.

> **Package naming note:** The core Python library is named `xgsfd` (`src/xgsfd/`) for compatibility with the sealed reference implementation, while the framework and repository are named **SAGE-FD**.

## Quick start (offline, no raw datasets required)

Use Python 3.12 or newer. From a fresh checkout, install the pinned runtime dependencies into an isolated environment and run:

```sh
python -m venv .venv
# Activate .venv for your platform
python -m pip install -r requirements.txt
python scripts/reproduce.py verify
python scripts/demo.py
python scripts/reproduce.py all --output outputs/paper-local
python -m unittest discover -s tests -v
```

- `reproduce.py verify` checks the SHA-256 digest of every tracked repository file against `manifests/release-integrity.json`.
- `demo.py` runs `waveform → PSD → measurements → probabilities → exact log-odds audit` on a deterministic synthetic two-tone waveform.
- `reproduce.py all` recomputes the SAGE-FD holdout rows of Table III from frozen confusion matrices, Table VIII from frozen out-of-fold predictions (including paired acquisition-bootstrap intervals and penalty-boundary counts), Table XIV from CWRU out-of-fold predictions, the repeated scores for Tables VI and VII, the adaptive and shifted-spectra results (Tables IX and XII), the measured latency/memory benchmark (Table XV), KAIST boundary results, six recovered cases from Table XVI, and Table XVII's physical audit, and redraws Figs. 3–5. For fitted-model exports, these commands verify and rescore archived outputs rather than retraining models from raw waveforms.

## Reproduction scope

| Scope | Inputs required | What runs | Reference |
| --- | --- | --- | --- |
| Self-contained verification & replay | This repository only | Integrity checks, unit tests, synthetic demo, Tables III/VI/VII/VIII/IX/XII/XIV/XV/XVI/XVII checks, Figs. 3–5 | [Artifact-by-artifact guide](docs/REPRODUCTION.md) |
| Full retraining from public datasets | Raw MAFAULDA, MD-CF, KAIST, or CWRU recordings | 54-fold Table VIII refits (`studies/table8/`), CWRU pipelines (`studies/cwru/`), KAIST & MD-CF reference holdouts | [Data guide](docs/DATA.md), [CWRU](docs/REPRODUCTION.md#cwru-retraining) |
| Sealed reference bundle | Separate external artifact root (`--external-root`) | Native waveform replay (`predict.py`, `evaluate.py`), candidate refit (`fit.py`), Figs. 2 and 6 from source | [External artifact requirements](docs/REPRODUCTION.md#external-artifacts) |

## Repository map

| Component | Where to look |
| --- | --- |
| Reference tables, figures, and per-item regeneration guide | [Reproduction guide](docs/REPRODUCTION.md), [snapshot identity](manifests/manuscript.json) |
| Acquisition IDs, grouped-fold roles, settings, and data sources | [Data guide](docs/DATA.md), [split manifests](evidence/splits/) |
| Core PSD, feature extraction, selection, and audit implementation | [Scientific protocol](docs/PROTOCOL.md), `src/xgsfd/` |
| Full retraining studies (Table VIII, CWRU, KAIST/MD-CF holdouts) | `studies/` |

## Scientific scope

The reference holdout was used during method development and is exploratory. The repeated grouped and condition-exclusion results apply to their respective recorded protocols. Attribution steers measurement construction and does not by itself establish a fault mechanism or a general performance advantage.

## Citation and license

Released under the [MIT License](LICENSE). Cite this software using [CITATION.cff](CITATION.cff) and name the exact software version used. Raw vibration datasets remain subject to their respective providers' access terms (see [docs/DATA.md](docs/DATA.md)).
