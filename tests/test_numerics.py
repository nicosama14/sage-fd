"""Analytic DSP/measurement checks independent of historical implementations."""
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from xgsfd.signal import native_psd
from xgsfd.features import mean_features
from xgsfd.model import probabilities, contrast
from xgsfd.regions import finite_cases
from xgsfd.metrics import acquisition_weights


class NumericsTests(unittest.TestCase):
    def test_density_and_demeaning(self):
        fs = 16000
        signal = np.sin(2*np.pi*1000*np.arange(fs)/fs)+17
        settings = dict(fs_hz=fs, min_hz=2, max_hz=7998, frequency_bins=3999)
        p = native_psd(signal, settings)
        self.assertEqual(p.shape, (3999, 5))
        np.testing.assert_allclose(2*p.sum(0), .5, atol=1e-7)
        self.assertEqual(int(p.mean(1).argmax()), 499)

    def test_flat_psd_and_micro_integration(self):
        values = mean_features(np.ones(20), [[0, 10]], 'spectral5')[0, 0]
        np.testing.assert_allclose(values, [10*np.log10(20), .5, 11, np.sqrt(33), 1], rtol=1e-6)
        micro = mean_features(np.ones(20), [[0, 20]], 'micro5')
        np.testing.assert_allclose(micro, 10*np.log10(8), rtol=1e-6)

    def test_exact_contrast_and_softmax(self):
        equation = dict(beta=[[1., -2.], [-3., 4.]], intercept=[2., -1.], TRAIN_reference=[.5, 1.])
        result = contrast([3., 2.], equation)
        self.assertAlmostEqual(result['log_odds'], result['reconstructed'])
        np.testing.assert_allclose(probabilities([10001., 10002.]), probabilities([1., 2.]))

    def test_conserved_acquisition_view_weights(self):
        samples = [dict(acquisition_id=a, class_id=c, role='TRAIN') for a, c in [('a',0),('a',0),('b',0),('c',1)]]
        weights = acquisition_weights(samples)
        np.testing.assert_allclose([weights[:2].sum(), weights[2], weights[3]], [1, 1, 2])
        np.testing.assert_allclose(np.tile(weights/13, 13).reshape(13, -1).sum(0), weights)
        self.assertEqual(len(finite_cases([[[0,32],[68,100]]], 100, True)), 13)
