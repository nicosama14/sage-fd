# Scientific protocol

## Native waveform to explicit diagnosis

1. Work with one native second from all the contemporaneous retained channels. Demean the second, take five periodic Hann frames of 0.5 seconds with a 0.125-second hop, and scale each one-sided spectrum by sampling frequency times window energy. Double the non-DC and non-Nyquist bins before cropping to the dataset support. Bins are spaced at 2 Hz.
2. Average the five frames in linear power units. For the local spectral family, compute integrated power in dB, the fraction of retained-channel power, centroid in Hz, spread in Hz and normalized Shannon entropy. The denominator for entropy is the logarithm of the number of bins in the interval. For full coverage, split each mother region into five integer-bin subbands and compute one log-integrated-power descriptor per subband. All bounds use half-open bin indices.
3. Concatenate active channels in sensor order and feature blocks in increasing region order within each channel. Apply the saved affine class-score equation and stable softmax.
4. For classes `k` and `r`, the difference of the two affine scores equals their log-odds. Compare each observed feature with its training reference and multiply that difference by the corresponding coefficient contrast. Add the reference contrast to recover the full log-odds.

The implementation is in `src/xgsfd/signal.py`, `features.py` and `model.py`. `scripts/demo.py` shows the complete inference path. Reference equations use the original class ordering and folded coefficients.

## Offline construction

The teacher consumes standardized log-PSD. Fit standardization and teacher parameters using TRAIN and use TRAIN-only attribution cohorts. Use the correct-class margin against the mean of the remaining class logits, apply the completeness criterion and aggregate positive attribution mass into channel rankings and class-excess frequency profiles. Training-only statistical and uniform alternatives enter the same comparison when specified by the respective protocol.

The frozen reference construction config gives the teacher seeds 1732–1734, the reference library, and logistic regularization grid. With a fixed budget, the selected channel count and five descriptors per region determine the number of regions at the given feature dimension. Fit with acquisition- and class-balanced weights. For local candidates that use boundary augmentation, divide each physical observation's weight across its eligible views. Evaluate the nominal view, joint shifts and single-edge perturbations using the finite-case construction contract.

For the reference holdout, the baseline is the spectral5 candidate selected on worst-case validation with the recorded tie order. Stage 2 admits a full-coverage candidate only when it improves worst-case validation strictly, maintains nominal validation within numerical tolerance, and increases neither channel count nor feature dimension. Worst-case validation for micro5 equals its nominal score. Keep the baseline on a tie. `scripts/select_model.py` replays this decision from the sealed catalog. Automatic promotion or new TEST-based selection is outside the original construction protocol.

## Evaluation and uncertainty

Keep all seconds of a physical acquisition in the same role. Repeat-specific out-of-fold metrics first pool the three disjoint TEST folds, then average the repeat scores. Macro-F1 gives each class equal weight. For a paired bootstrap, resample complete acquisitions within each class and share every draw across methods and fitted repetitions. The resulting intervals are conditional on the fitted predictors and the observed acquisitions.

The synthetic frequency translation shifts PSD bins with exposed bins zero-filled while keeping nominal extraction coordinates and the fitted classifier fixed. It is a different experiment from shifting a feature's extraction boundary. To reproduce physical condition transfer, keep each excluded speed or torque load absent from both development roles. Distinguish the nine-fold MD-CF budget sweep from the 18-fold ten-feature comparison and the reference-sized holdouts.

The learned guidance comparisons depend on dataset, budget and selection objective. The inference latency depends on CPU, thread conditions, waveform inputs and timer setup. Use the [artifact guide](REPRODUCTION.md) to identify the evidence appropriate to a particular claim.
