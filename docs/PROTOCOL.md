# Scientific protocol

## Native waveform to explicit diagnosis

1. Process one native second across all active synchronized channels. Remove the channel mean, apply five periodic Hann windows of 0.5 s with a 0.125 s hop, and normalize each one-sided spectrum by sampling frequency times window energy. Double non-DC and non-Nyquist bins before cropping to the dataset frequency support (2 Hz bin spacing).
2. Average the five frames in linear power units. For `spectral5`, compute band power level in dB (`level_db`), fraction of channel power (`relative_power`), spectral centroid in Hz (`centroid_hz`), spectral spread in Hz (`spread_hz`), and normalized Shannon entropy (`normalized_entropy`, normalized by $\ln B$ for a band of $B$ bins). For `micro5`, partition each mother region into five integer-bin subbands and compute one log-integrated-power descriptor per subband. All bin bounds are half-open `[a, b)`.
3. Concatenate active channels in sensor order and feature blocks in increasing frequency order within each channel. Evaluate the folded affine class-score equation and stable softmax.
4. For any two classes $k$ and $r$, the difference of their affine scores equals their log-odds. Multiplying each observed feature's deviation from its `TRAIN` reference by the corresponding coefficient contrast and adding the reference contrast recovers the exact log-odds to machine precision.

The implementation lives in `src/xgsfd/signal.py`, `src/xgsfd/features.py`, and `src/xgsfd/model.py`. `scripts/demo.py` demonstrates the complete waveform-to-audit path.

## Offline construction and two-stage selection

1. The teacher CNN consumes standardized log-PSD tensors fitted strictly on `TRAIN`. Integrated Gradients are computed on `TRAIN`-only discovery cohorts (balanced across classes, one second per acquisition) using the correct-class margin against the mean of the remaining class logits, checked for completeness, and aggregated into absolute channel mass rankings and class-excess positive frequency profiles.
2. Under a fixed feature budget (five descriptors per region per active channel), the candidate library spans uniform bands (`G`, `B2`, `B4`), channel subsets (`C1`–`C3`), narrow non-overlapping windows (`L1`–`L4`), and full-coverage quantile partitions (`P2`, `P4`). All classifiers use `TRAIN`-only standardization, acquisition- and class-balanced multinomial logistic regression (`L2` grid $C \in \{0.1, 1.0, 10.0\}$), and boundary-perturbed fitting (`N1A1`) for localized descriptors.
3. **Stage 1** selects the `spectral5` candidate maximizing worst-case validation Macro-F1 across the finite boundary-perturbation views (with nominal `VAL` Macro-F1, `VAL` log-loss, smaller channel count, smaller dimension, and smaller $C$ as tie-breakers). **Stage 2** admits a full-coverage `micro5` candidate only when it strictly improves worst-case validation Macro-F1 over the Stage 1 incumbent, preserves nominal validation Macro-F1 within numerical tolerance, and increases neither channel count nor feature dimension. `TEST` is never accessed during training, attribution, or selection (`scripts/select_model.py` replays this rule from the sealed catalog).

## Evaluation and uncertainty

All one-second observations from a physical acquisition stay in the same partition (`TRAIN`, `VAL`, or `TEST`). In repeated grouped cross-validation, repeat-specific out-of-fold metrics pool the three disjoint `TEST` folds before averaging across repetitions. Macro-F1 weights all classes equally. Paired 95% confidence intervals resample whole acquisitions within each class with shared draws across methods and fitted repetitions; intervals are conditional on the fitted predictors and observed acquisitions.

Synthetic frequency-shift tests translate PSD bins with exposed bins zero-filled while holding nominal extraction coordinates and fitted classifier weights fixed. Excluded-speed (MD-CF) and excluded-load (KAIST) evaluations hold every test operating condition absent from both `TRAIN` and `VAL`. Single-split reference holdouts illustrate construction, ablations, and exact decision audits, while comparative generalization claims rest on the repeated grouped and excluded-condition protocols.
