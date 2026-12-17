"""tools/compare_training.py: the four ways of training the demo model."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import compare_training  # noqa: E402
from signal_config import FEATURE_NAMES  # noqa: E402


class CompareTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real_rows = compare_training.real_packet_rows()
        cls.textbook, cls.loose, cls.app, cls.per_condition = compare_training.measure(
            42, captures_per_class=100, probe_captures=10, real_rows=cls.real_rows
        )

    def test_the_real_windows_are_the_28_inside_a_packet(self):
        self.assertEqual(self.real_rows.shape, (28, len(FEATURE_NAMES)))

    def test_textbook_training_declines_what_it_never_saw(self):
        # Shaped pulses, part-filled bands, and a wandering carrier are all
        # unlike its training data: it flags the probes and everything else.
        self.assertEqual(self.textbook.real_named, 0)
        self.assertGreater(self.textbook.uncertain, 0.4)

    def test_random_channels_alone_name_the_real_windows_and_the_probes_too(self):
        self.assertGreaterEqual(self.loose.real_named, 26)
        self.assertLess(self.loose.flagged["8PSK"], 0.6)
        self.assertLess(self.loose.flagged["16-QAM"], 0.4)

    def test_the_app_s_model_names_the_real_windows_and_flags_the_probes(self):
        self.assertGreaterEqual(self.app.real_named, 26)
        self.assertEqual(self.app.real_wrong, 0)
        self.assertGreaterEqual(self.app.flagged["8PSK"], 0.95)
        self.assertGreater(self.app.flagged["16-QAM"], self.loose.flagged["16-QAM"] + 0.3)
        self.assertLess(self.app.uncertain, 0.1)
        self.assertGreater(self.app.accuracy, 0.97)

    def test_one_fit_per_condition_is_not_clearly_better(self):
        # Why the app keeps the simpler check: the elaborate one flags no more.
        for kind in ("8PSK", "16-QAM", "tone"):
            with self.subTest(kind=kind):
                self.assertLessEqual(self.per_condition.flagged[kind], self.app.flagged[kind] + 0.1)

    def test_the_tool_writes_a_table_with_a_row_per_variant(self):
        with tempfile.TemporaryDirectory() as folder:
            with redirect_stdout(StringIO()):
                code = compare_training.main(
                    ["--seeds", "5", "--captures-per-class", "40", "--probe-captures", "3",
                     "--output-dir", folder]
                )
            self.assertEqual(code, 0)
            text = (Path(folder) / "training_comparison.md").read_text()
        for variant in compare_training.VARIANTS:
            self.assertIn(f"| {variant.name} |", text)
        self.assertIn("of 28 |", text)


if __name__ == "__main__":
    unittest.main()
