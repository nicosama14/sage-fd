"""Run native waveform-to-decision inference on a deterministic synthetic signal."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xgsfd.model import contrast, predict
from xgsfd.signal import native_psd


def main():
    fs = 16000
    t = np.arange(fs) / fs
    waveform = np.sin(2*np.pi*1000*t) + 0.1*np.sin(2*np.pi*3500*t)
    settings = dict(fs_hz=fs, min_hz=2, max_hz=7998, frequency_bins=3999)
    equation = dict(family="micro5", channel_intervals=[[[0, 1250]]],
                    beta=[[-0.2, 0.1, -0.3, 0.2, -0.1], [0.2, -0.1, 0.3, -0.2, 0.1]],
                    intercept=[0.1, -0.1], TRAIN_reference=[-80., -80., -80., -80., -80.])
    psd = native_psd(waveform, settings)
    phi, logits, probs = predict({0: psd}, equation)
    audit = contrast(phi, equation)
    np.testing.assert_allclose(audit["log_odds"], audit["reconstructed"], atol=1e-12, rtol=0)
    print(json.dumps(dict(input="synthetic two-tone waveform", sampling_rate_hz=fs,
                          psd_shape=list(psd.shape), measurements_db=phi.tolist(),
                          logits=logits.tolist(), probabilities=probs.tolist(), audit=audit), indent=2))


if __name__ == "__main__":
    main()
