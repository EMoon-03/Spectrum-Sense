"""tools/detection_curves.py: the "uncertain" answer measured as a detector."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import detection_curves as dc  # noqa: E402
from signal_config import UNCERTAIN  # noqa: E402
from spectrum_sense import build_demo_model  # noqa: E402


class CurveMathTests(unittest.TestCase):
    def test_area_under_the_curve(self):
        known = np.arange(10.0)
        self.assertEqual(dc.auroc(known, known + 100), 1.0)
        self.assertEqual(dc.auroc(known, known - 100), 0.0)
        self.assertEqual(dc.auroc(known, known), 0.5)  # ties count half
        rng = np.random.default_rng(0)
        self.assertAlmostEqual(dc.auroc(rng.normal(size=4000), rng.normal(size=4000)), 0.5, delta=0.03)

    def test_flagged_share_grows_as_more_known_windows_are_declined(self):
        rng = np.random.default_rng(1)
        known, probe = rng.normal(size=2000), rng.normal(loc=1.5, size=2000)
        shares = [dc.flagged_at(known, probe, declined) for declined in (0.01, 0.05, 0.2, 0.5)]
        self.assertEqual(shares, sorted(shares))
        self.assertLess(shares[0], 0.3)
        self.assertGreater(shares[-1], 0.9)
        np.testing.assert_allclose(dc.curve(known, probe, np.array([0.01, 0.5])), [shares[0], shares[-1]])

    def test_the_two_readings_of_one_limit_agree(self):
        # Declining the share that flags 90% of the probe flags 90% of the probe.
        rng = np.random.default_rng(2)
        known, probe = rng.normal(size=5000), rng.normal(loc=1.0, size=5000)
        declined = dc.declined_for(known, probe, 0.9)
        self.assertAlmostEqual(dc.flagged_at(known, probe, declined), 0.9, delta=0.01)

    def test_half_point_interpolates(self):
        self.assertAlmostEqual(dc.half_point((-4, -2, 0), (0.2, 0.4, 0.8)), -1.5)
        self.assertIsNone(dc.half_point((-4, -2, 0), (0.1, 0.2, 0.3)))


class MeasuredCurveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = dc.measure(42, probe_captures=10, probe_snrs=(4, 10), sensitivity_snrs=(-12, -2, 6))

    def test_it_measures_the_app_s_model(self):
        # Same captures, split, and seed as the app: the same distance limit.
        self.assertAlmostEqual(self.result.limit, build_demo_model().model.distance_threshold)
        self.assertEqual(len(self.result.known), 600)

    def test_the_limit_declines_about_what_it_was_set_to(self):
        # Set to decline 2.5% of calibration windows; held-out windows are other captures.
        self.assertTrue(0.005 <= self.result.declined <= 0.06, self.result.declined)

    def test_a_tone_and_8psk_separate_from_known_signals(self):
        for snr in (4, 10):
            self.assertGreater(dc.auroc(self.result.known, self.result.probes["tone", snr]), 0.99)
        self.assertGreater(dc.auroc(self.result.known, self.result.probes["8PSK", 10]), 0.99)

    def test_16_qam_separates_better_than_the_app_s_limit_shows(self):
        known, low, high = self.result.known, self.result.probes["16-QAM", 4], self.result.probes["16-QAM", 10]
        self.assertGreater(dc.auroc(known, high), dc.auroc(known, low))
        self.assertGreater(dc.auroc(known, high), 0.95)
        # A looser limit flags more of it, at the price of declining more known windows.
        self.assertGreater(dc.flagged_at(known, high, 0.10), dc.flagged_at(known, high, 0.025))
        self.assertGreater(dc.flagged_at(known, high, 0.10), 0.9)

    def test_a_sinking_signal_is_missed_not_misnamed(self):
        for label in dc.SIGNALS:
            with self.subTest(label=label):
                far_below = self.result.outcomes[label, -12]
                inside = self.result.outcomes[label, 6]
                self.assertGreater(far_below["called noise"], 0.9)
                self.assertGreater(inside["named correctly"], 0.9)
                for snr in (-12, -2, 6):
                    outcome = self.result.outcomes[label, snr]
                    self.assertAlmostEqual(sum(outcome.values()), 1.0)
                    self.assertLessEqual(outcome["given another class"], 0.05)
        self.assertEqual(self.result.noise_named, 0.0)


class ToolTests(unittest.TestCase):
    def test_it_writes_the_report_and_the_figure(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            code = dc.main(["--seeds", "7", "--captures-per-class", "40", "--probe-captures", "2",
                            "--output-dir", folder])
            text = (Path(folder) / "detection_curves.md").read_text()
            picture = (Path(folder) / "detection_curves.png").read_bytes()
        self.assertEqual(code, 0)
        self.assertTrue(picture.startswith(b"\x89PNG"))
        for heading in ("## The operating point", "## Unknown-signal detection", "## What moving the limit would buy",
                        "## Sensitivity"):
            self.assertIn(heading, text)
        for kind in dc.PROBE_KINDS:
            self.assertIn(f"| {kind} | 10 dB |", text)
        self.assertIn(UNCERTAIN.capitalize(), text)


if __name__ == "__main__":
    unittest.main()
