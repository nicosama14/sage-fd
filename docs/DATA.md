# Data and partitions

Download data from the original providers and keep it in a data directory of your choice. The repository includes acquisition records and hashes, not raw waveforms. The prepared PSD representation is described in the [protocol](PROTOCOL.md).

| Dataset | Provider and files | Analysis subset |
| --- | --- | --- |
| MAFAULDA | [UFRJ Machinery Fault Database](https://www02.smt.ufrj.br/~offshore/mfs/page_01.html), source CSVs by fault category | 1,175 five-second acquisitions, six accelerometer axes at 50 kHz, bins at 2–5,000 Hz. The acquisition IDs retain the provider’s fault directory and source stem. |
| MD-CF | [Lee et al., subset 1, V1](https://data.mendeley.com/datasets/53vtnjy6c6/1), deep-groove ball-bearing archive | 66 single-fault or healthy acquisitions, one vibration channel named `Data` at 16 kHz. Use the `BearingType_DeepGrooveBall/SamplingRate_16000` tree. Bins at 2–7,998 Hz. |
| KAIST | [Jung et al., varying load, V6](https://data.mendeley.com/datasets/ztmf3m7h5x/6), `vibration.zip` | 45 acquisitions across 0, 2 and 4 Nm. Use the four native `Point1`–`Point4` vibration channels sampled at 25.6 kHz, with bins at 2–10,000 Hz. |
| CWRU | [Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file), 12 kHz drive-end records and corresponding healthy reference signals | Shared comparison of two pipelines on 64 physical acquisition groups. The exact-signal alias groups and fold assignments were reconstructed and are included in the [CWRU source manifest](../evidence/cwru/inputs.json). Ordinary file-level random splitting does not implement the comparison protocol. |

## Acquisition assignments for Table VIII

The [split CSVs](../evidence/splits) contain the exact assignments used to produce the Table VIII prediction exports. Each row gives the physical acquisition ID, class index, number of one-second observations, source-relative filename, source-file SHA-256, and one role column per fold. An acquisition and its observation rows appear in exactly one TEST fold of each repetition. The two baseline families use the same roles. Paths are relative to the corresponding provider's extracted subset. Archives can introduce extra wrapper directories.

| Dataset | Acquisitions | Seconds | Six repetition seeds |
| --- | ---: | ---: | --- |
| MAFAULDA | 1,175 | 5,875 | 30811, 30812, 30813, 30821, 30822, 30823 |
| MD-CF | 66 | 5,280 | 30611, 30612, 30613, 31111, 31112, 31113 |
| KAIST | 45 | 4,500 | 30711, 30712, 30713, 30721, 30722, 30723 |

Use `source_file` and `sha256` together when locating input files. A matching basename alone is insufficient. For example, on Windows use `Get-FileHash -Algorithm SHA256 <file>`. On Linux or macOS use `shasum -a 256 <file>`.

The [data manifest](../manifests/data.json) preserves the original holdout role counts, class and sensor ordering, sampling rates, eligible-record rules and expected SHA-256 values of the prepared PSDs. For exact reference-holdout evaluation, obtain the matching per-role JSONL and PSDs described below. The Table VIII role assignments are for the repeated baseline comparison.

## Prepared reference inputs

The reference-holdout loader expects the following inside an externally supplied artifact root.

```text
data/prepared/<dataset>/
  settings.json
  manifests/TRAIN.jsonl
  manifests/VAL.jsonl
  manifests/TEST.jsonl
  psd/<original hash-named .npy or .npz>
```

Role rows identify the dataset, role, acquisition ID, sample ID, segment index, channel index, sample offset, sample length, class index and prepared PSD filename. Arrays index second × channel × frequency × five frames. The released loader resolves the PSD basename under the declared root and retains original observation identities. The JSONL files and prepared arrays are external. [External artifact requirements](REPRODUCTION.md#external-artifacts)
