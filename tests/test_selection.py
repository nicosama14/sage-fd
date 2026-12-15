"""Meaningful selection contracts: no TEST influence or fabricated stress."""
import copy
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from xgsfd.selection import extend


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.base = dict(id='baseline', family='spectral5', dimension=20, selected_channels=[0],
                         VAL=.90, VAL_worst=.90)
        self.micro = dict(id='micro', family='micro5', dimension=20, selected_channels=[0],
                          VAL=.92, VAL_balanced_logloss=.2, C=10, mode='full_coverage', seed=1733,
                          channel_intervals=[[[0, 100]]])

    def test_strict_gate_and_ties(self):
        self.assertEqual(extend(self.base, [self.micro])[0]['id'], 'micro')
        self.assertEqual(extend(self.base, [dict(self.micro, VAL=.90)])[0]['id'], 'baseline')

    def test_no_budget_growth_or_nominal_loss(self):
        self.assertEqual(extend(self.base, [dict(self.micro, dimension=25)])[0]['id'], 'baseline')
        robust = dict(self.base, VAL=.98, VAL_worst=.89)
        self.assertEqual(extend(robust, [self.micro])[0]['id'], 'baseline')

    def test_unmeasured_local_stress_cannot_accept(self):
        with self.assertRaises(ValueError):
            extend(self.base, [dict(self.micro, mode='narrow_positive')])
        low = dict(self.micro, mode='narrow_positive', VAL=.70)
        self.assertEqual(extend(self.base, [low])[0]['id'], 'baseline')

    def test_test_fields_do_not_influence_selection(self):
        first = extend(self.base, [self.micro])[0]['id']
        adversarial = copy.deepcopy(self.micro)
        adversarial['TEST'] = {'macro_f1': 0.0}
        self.assertEqual(first, extend(dict(self.base, TEST={'macro_f1': 1.}), [adversarial])[0]['id'])
