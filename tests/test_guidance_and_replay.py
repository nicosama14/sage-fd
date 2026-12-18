"""Unit checks for guidance/region construction and offline replay smoke tests."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from xgsfd.guidance import frequency_profile
from xgsfd.regions import channel_subset, coverage_regions, narrow_regions


class GuidanceAndRegionsTests(unittest.TestCase):
    def test_frequency_profile_cancels_shared_background(self):
        p = np.zeros((3, 2, 100), dtype=float)
        p[:, :, 10] = 5.0
        p[0, :, 40] = 50.0
        p[1, :, 60] = 50.0
        p[2, :, 80] = 50.0
        profile = frequency_profile(p)
        self.assertEqual(profile.shape, (100,))
        self.assertAlmostEqual(float(profile.sum()), 1.0, places=12)
        self.assertEqual(float(profile[10]), 0.0)
        self.assertGreater(float(profile[40]), 0.3)
        self.assertGreater(float(profile[60]), 0.3)
        self.assertGreater(float(profile[80]), 0.3)

        with self.assertRaises(ValueError):
            frequency_profile(np.ones((3, 2, 20), dtype=float))
        with self.assertRaises(ValueError):
            frequency_profile(np.ones((1, 2, 20), dtype=float))

    def test_channel_subset_narrow_and_coverage_regions(self):
        self.assertEqual(channel_subset([0.2, 0.5, 0.5, 0.1], 2), [1, 2])
        with self.assertRaises(ValueError):
            channel_subset([0.2, 0.8], 2)

        profile = np.zeros(200, dtype=float)
        profile[10:20] = 2.0
        profile[120:130] = 1.0
        windows = narrow_regions(profile, count=2, width=32)
        self.assertEqual(len(windows), 2)
        self.assertLessEqual(windows[0][1], windows[1][0])
        self.assertEqual([b - a for a, b in windows], [32, 32])
        self.assertTrue(windows[0][0] <= 10 and windows[0][1] >= 20)
        self.assertTrue(windows[1][0] <= 120 and windows[1][1] >= 130)

        regions = coverage_regions(profile, count=4, minimum=32)
        self.assertEqual(len(regions), 4)
        self.assertEqual(regions[0][0], 0)
        self.assertEqual(regions[-1][1], 200)
        for idx, (a, b) in enumerate(regions):
            self.assertGreaterEqual(b - a, 32)
            if idx > 0:
                self.assertEqual(regions[idx - 1][1], a)


class OfflineReplaySmokeTests(unittest.TestCase):
    def test_cli_entry_points_self_contained(self):
        for cmd in (
            [sys.executable, str(ROOT / "scripts/demo.py")],
            [sys.executable, str(ROOT / "scripts/verify.py")],
            [sys.executable, str(ROOT / "scripts/select_model.py")],
            [sys.executable, str(ROOT / "scripts/predict.py"), "--dataset", "MD-CF"],
            [sys.executable, str(ROOT / "scripts/evaluate.py")],
        ):
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
            self.assertTrue(proc.stdout.strip(), f"Empty output from {cmd}")

    def test_reproduce_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "repro"
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/reproduce.py"), "all", "--output", str(out)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            for name in (
                "table-03-selected-sage-fd.csv",
                "table-03-system-comparison.csv",
                "table-04-md-cf-ablation.csv",
                "table-05-kaist-controls.csv",
                "table-06-kaist.csv",
                "table-06-md-cf.csv",
                "table-07-mafaulda.csv",
                "table-08.csv",
                "table-08-checks.json",
                "table-09-adaptive.csv",
                "table-10-excluded-speeds.csv",
                "table-11-matched-loads.csv",
                "table-12-spectral-shift.csv",
                "table-14.csv",
                "table-15-measured-cost.csv",
                "table-15-reference-latency.csv",
                "table-16-audited-cases.json",
                "table-17.csv",
                "kaist-boundary-recipes.csv",
                "02-spectral-geometries.pdf",
                "03-boundary-robustness.pdf",
                "04-feature-budget.pdf",
                "05-excluded-speed.pdf",
                "06-decision-audits.pdf",
                "16-decision-audit-rows.tex",
            ):
                target = out / name
                self.assertTrue(target.is_file(), f"Missing generated artifact: {name}")
                self.assertGreater(target.stat().st_size, 0, f"Empty generated artifact: {name}")
