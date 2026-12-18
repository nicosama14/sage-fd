# Data and partitions

Download the raw vibration recordings from their original providers and store them in a local directory of your choice. This repository contains acquisition inventories, SHA-256 checksums, split assignments, and self-contained verification records, not raw waveforms. The native PSD definition is documented in the [scientific protocol](PROTOCOL.md).

| Dataset | Provider and files | Analysis subset |
| --- | --- | --- |
| MAFAULDA | [UFRJ Machinery Fault Database](https://www02.smt.ufrj.br/~offshore/mfs/page_01.html), source CSVs by fault category | 1,175 five-second acquisitions, six accelerometer axes at 50 kHz, bins at 2–5,000 Hz (2,500 bins). Acquisition IDs retain the provider's fault directory and source stem. |
| MD-CF | [Lee et al., subset 1, V1](https://data.mendeley.com/datasets/53vtnjy6c6/1), deep-groove ball-bearing archive | 66 single-fault or healthy acquisitions, one vibration channel (`Data`) at 16 kHz under `BearingType_DeepGrooveBall/SamplingRate_16000`. Bins at 2–7,998 Hz (3,999 bins). |
| KAIST | [Jung et al., varying load, V6](https://data.mendeley.com/datasets/ztmf3m7h5x/6), `vibration.zip` | 45 acquisitions across 0, 2, and 4 Nm using all four native `Point1`–`Point4` channels at 25.6 kHz. Bins at 2–10,000 Hz (5,000 bins). |
| CWRU | [Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file), 12 kHz drive-end records and healthy references | 64 physical acquisition groups (740 one-second observations) with exact-signal alias groups and three grouped folds recorded in [`evidence/cwru/inputs.json`](../evidence/cwru/inputs.json). |

## Acquisition split manifests

The split CSVs in [`evidence/splits/`](../evidence/splits/) record every physical acquisition across MAFAULDA, MD-CF, and KAIST: `acquisition_id`, `class_id`, `seconds`, `source_file`, `sha256`, the `reference_holdout` assignment (`TRAIN`/`VAL`/`TEST`), and all 18 repeated grouped cross-validation columns (`repeat<seed>_fold<0|1|2>`). Every one-second segment from a physical acquisition stays in the same role, and in each repetition every acquisition appears in exactly one `TEST` fold.

| Dataset | Acquisitions | Seconds | Reference holdout (`TRAIN / VAL / TEST`) | Six repetition seeds |
| --- | ---: | ---: | :---: | --- |
| MAFAULDA | 1,175 | 5,875 | 587 / 195 / 393 | 30811, 30812, 30813, 30821, 30822, 30823 |
| MD-CF | 66 | 5,280 | 44 / 11 / 11 | 30611, 30612, 30613, 31111, 31112, 31113 |
| KAIST | 45 | 4,500 | 33 / 6 / 6 | 30711, 30712, 30713, 30721, 30722, 30723 |

Paths in `source_file` are relative to each provider's extracted dataset root. Verify both `source_file` and `sha256` when preparing local files (for example, `Get-FileHash -Algorithm SHA256 <file>` on Windows or `shasum -a 256 <file>` on Linux/macOS).

## Self-contained verification bundle

The [`evidence/reference-holdout/`](../evidence/reference-holdout/) directory packages the adopted linear equations, `TRAIN` attribution profiles, validation selection catalog, reference predictions, example native waveforms, factorial boundary curves, and 21 audited test decisions so that `scripts/verify.py`, `scripts/select_model.py`, `scripts/predict.py`, `scripts/evaluate.py`, and `scripts/reproduce.py` run offline with zero external downloads. Signal settings, sensor ordering, and class labels are recorded in [`manifests/data.json`](../manifests/data.json).
