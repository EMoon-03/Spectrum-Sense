"""symbol_rate.py: measuring a recording's symbol rate from its power."""

from contextlib import redirect_stdout
from fractions import Fraction
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np
from scipy.signal import resample_poly

from app.main import app
from iq_formats import load_recording
from prepare import PrepareSettings, prepare_recording
from signal_config import SAMPLES_PER_SYMBOL, UNCERTAIN
from spectrum_sense import (
    TEXTBOOK,
    band_noise,
    complex_gaussian,
    draw_channel,
    generate_capture,
    generate_probe_capture,
)
from symbol_rate import (
    MAX_SAMPLES_PER_SYMBOL,
    MIN_STRENGTH,
    estimate_symbol_rate,
    measure_timing,
    occupied_band,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "intelsat37e_qpsk_excerpt.sigmf"
TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import scan_recording  # noqa: E402

# Samples per symbol the simulated recordings are resampled to, from the
# generator's 8: below it, above it, and not whole numbers.
TIMINGS = (2.5, 3, 4, 5, 6.4, 8, 10, 12.5, 16, 20, 32)


def at_timing(samples: np.ndarray, per_symbol: float) -> np.ndarray:
    ratio = Fraction(per_symbol / SAMPLES_PER_SYMBOL).limit_denominator(50)
    if ratio == 1:
        return samples
    return resample_poly(samples, ratio.numerator, ratio.denominator)


def rectangular(label: str, per_symbol: int, count: int, snr_db: float, rng) -> np.ndarray:
    """Rectangular pulses made at per_symbol samples each, in white noise."""
    symbols = rng.choice((-1.0, 1.0), count // per_symbol + 2).astype(complex)
    if label == "QPSK":
        symbols = (symbols + 1j * rng.choice((-1.0, 1.0), len(symbols))) / np.sqrt(2)
    signal = np.repeat(symbols, per_symbol)[int(rng.integers(0, per_symbol)) :][:count]
    signal = signal * np.exp(1j * (rng.uniform(0, 2 * np.pi) + 2 * np.pi * rng.uniform(-0.01, 0.01) * np.arange(count)))
    return signal + complex_gaussian(rng, count) * 10 ** (-snr_db / 20)


def tally(recordings, per_symbol: float) -> tuple[int, int, int]:
    """(right within 1%, no answer, wrong) over the recordings."""
    right = none = wrong = 0
    for samples in recordings:
        estimate = estimate_symbol_rate(samples)
        if estimate is None:
            none += 1
        elif abs(estimate.samples_per_symbol - per_symbol) <= 0.01 * per_symbol:
            right += 1
        else:
            wrong += 1
    return right, none, wrong


class RealRecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recording = load_recording(EXAMPLE.name, EXAMPLE.read_bytes())

    def test_the_bundled_recording_s_rate_is_found(self):
        # Its SigMF description says 125 symbols per second at 500 samples per second.
        estimate = estimate_symbol_rate(self.recording.samples)
        self.assertAlmostEqual(estimate.rate * self.recording.sample_rate, 125.0, delta=0.25)
        self.assertAlmostEqual(estimate.samples_per_symbol, 4.0, delta=0.01)
        self.assertGreater(estimate.strength, MIN_STRENGTH)

    def test_the_suggested_preparation_is_the_one_the_readme_uses(self):
        timing = measure_timing(self.recording.samples, self.recording.sample_rate)
        self.assertEqual(timing.suggested, PrepareSettings(symbol_rate=125.0))
        self.assertFalse(timing.matches)
        self.assertIn("about 125 times per second", timing.summary)
        self.assertIn("4.00 samples per symbol", timing.summary)
        prepared = prepare_recording(self.recording, timing.suggested)
        self.assertEqual(prepared.ratio, (2, 1))
        # Prepared that way, it is at the model's timing and nothing more is suggested.
        again = measure_timing(prepared.recording.samples, prepared.recording.sample_rate)
        self.assertTrue(again.matches)
        self.assertIsNone(again.suggested)
        self.assertIn("No resampling is needed", again.summary)

    def test_without_a_sample_rate_a_factor_is_suggested(self):
        timing = measure_timing(self.recording.samples, None)
        self.assertIsNone(timing.symbol_rate)
        self.assertEqual(timing.suggested, PrepareSettings(factor=2.0))
        self.assertIn("about every 4.00 samples", timing.summary)

    def test_the_signal_s_band_is_found(self):
        center, half_width = occupied_band(self.recording.samples / np.std(self.recording.samples))
        # The README measures the signal about 83 Hz below the center of a 500 Hz band.
        self.assertAlmostEqual(center * 500, -83, delta=25)
        self.assertTrue(40 <= half_width * 500 <= 90, half_width * 500)


class SimulatedRecordingTests(unittest.TestCase):
    def test_random_channels_at_many_timings(self):
        # BPSK and QPSK through random channels (both pulse shapes, part-filled
        # bands, a wandering carrier), 16,384 samples each at 8 samples per
        # symbol before resampling. Measured: 129 of 132 right, 3 with no
        # answer, none wrong. A missing answer costs the user a number to type;
        # a wrong one would mislead, so the floors are not symmetric.
        rng = np.random.default_rng(0)
        right = none = wrong = 0
        for per_symbol in TIMINGS:
            recordings = [
                at_timing(generate_capture(("BPSK", "QPSK")[i % 2], rng, 16, channel=draw_channel(rng))[0].ravel(), per_symbol)
                for i in range(12)
            ]
            counts = tally(recordings, per_symbol)
            with self.subTest(samples_per_symbol=per_symbol):
                self.assertGreaterEqual(counts[0], 9)
                self.assertEqual(counts[2], 0)
            right, none, wrong = right + counts[0], none + counts[1], wrong + counts[2]
        self.assertGreaterEqual(right, 0.9 * len(TIMINGS) * 12)
        self.assertEqual(wrong, 0)

    def test_rectangular_pulses_need_the_filters(self):
        # Unfiltered, a rectangular pulse's power is flat and has no line.
        # Measured: 47 of 48 right, 1 with no answer.
        rng = np.random.default_rng(1)
        for per_symbol in (4, 8, 16, 25):
            recordings = [
                rectangular(("BPSK", "QPSK")[i % 2], per_symbol, 16384, rng.uniform(-2, 14), rng) for i in range(12)
            ]
            right, _, wrong = tally(recordings, per_symbol)
            with self.subTest(samples_per_symbol=per_symbol):
                self.assertGreaterEqual(right, 10)
                self.assertEqual(wrong, 0)

    def test_other_digital_signals_have_a_symbol_rate_too(self):
        rng = np.random.default_rng(2)
        for kind in ("8PSK", "16-QAM"):
            recordings = [
                generate_probe_capture(kind, rng, 16, snr_db=8, channel=draw_channel(rng)).ravel() for _ in range(12)
            ]
            right, _, wrong = tally(recordings, SAMPLES_PER_SYMBOL)
            with self.subTest(kind=kind):
                self.assertGreaterEqual(right, 10)
                self.assertEqual(wrong, 0)

    def test_the_fundamental_is_chosen_over_its_harmonics(self):
        # Rectangular pulses resampled to a higher rate have lines at multiples
        # of the symbol rate, and one at the old sample rate, taller than the
        # symbol rate's own.
        rng = np.random.default_rng(3)
        recordings = [
            at_timing(generate_capture("QPSK", rng, 16, snr_db_override=10, channel=TEXTBOOK)[0].ravel(), 32)
            for _ in range(8)
        ]
        self.assertEqual(tally(recordings, 32), (8, 0, 0))


class NoSymbolRateTests(unittest.TestCase):
    def test_noise_and_tones_give_no_estimate(self):
        rng = np.random.default_rng(4)
        made = {
            "white noise": lambda: complex_gaussian(rng, int(rng.choice((4096, 16384, 65536)))),
            "part-band noise": lambda: band_noise(rng, 16384, rng.uniform(0.3, 0.9)),
            "tone": lambda: generate_probe_capture("tone", rng, 16, snr_db=rng.uniform(-2, 14)).ravel(),
        }
        for name, make in made.items():
            with self.subTest(kind=name):
                found = [estimate_symbol_rate(make()) for _ in range(40)]
                self.assertEqual(sum(item is not None for item in found), 0)

    def test_the_summary_says_what_that_means(self):
        timing = measure_timing(complex_gaussian(np.random.default_rng(5), 8192), 48000.0)
        self.assertIsNone(timing.estimate)
        self.assertIsNone(timing.suggested)
        self.assertFalse(timing.matches)
        self.assertIn("No symbol rate was found", timing.summary)
        self.assertIn(f"{MAX_SAMPLES_PER_SYMBOL:g} samples per symbol", timing.summary)

    def test_degenerate_input_gives_no_estimate(self):
        for samples in (np.zeros(4096, complex), np.ones(100, complex), np.full(4096, np.nan + 0j), np.array([], complex)):
            self.assertIsNone(estimate_symbol_rate(samples))

    def test_a_frequency_shift_does_not_change_the_estimate(self):
        rng = np.random.default_rng(6)
        samples = generate_capture("QPSK", rng, 16, snr_db_override=8, channel=draw_channel(rng))[0].ravel()
        shifted = samples * np.exp(2j * np.pi * 0.11 * np.arange(len(samples)))
        first, second = estimate_symbol_rate(samples), estimate_symbol_rate(shifted)
        self.assertAlmostEqual(first.rate, second.rate, places=5)


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = TestClient(app)
        cls.client = cls.context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def test_one_click_names_the_bundled_recording(self):
        first = self.client.post("/analyze/example", json={}).json()
        timing = first["timing"]
        self.assertTrue(timing["found"])
        self.assertEqual(timing["symbol_rate"], 125.0)
        self.assertAlmostEqual(timing["samples_per_symbol"], 4.0, delta=0.01)
        self.assertFalse(timing["matches_model"])
        self.assertEqual(timing["suggested"]["symbol_rate"], 125.0)
        self.assertEqual({item["label"] for item in first["windows"]}, {UNCERTAIN})
        # What the page's "Use the measured rate" button sends.
        prepared = self.client.post(f"/runs/{first['run_id']}/prepare", json=timing["suggested"]).json()
        counts = {item["label"]: item["count"] for item in prepared["counts"]}
        self.assertGreaterEqual(counts["QPSK"], 26)
        self.assertEqual(counts["BPSK"], 0)
        self.assertEqual(prepared["preparation"]["samples_per_symbol"], 8)
        # The measurement describes the recording as loaded, so it does not change.
        self.assertEqual(prepared["timing"], timing)

    def test_an_upload_of_noise_gets_no_suggestion(self):
        noise = complex_gaussian(np.random.default_rng(7), 8192).astype(np.complex64)
        response = self.client.post("/analyze", files={"files": ("noise.cf32", noise.tobytes())})
        self.assertEqual(response.status_code, 200, response.text)
        timing = response.json()["timing"]
        self.assertFalse(timing["found"])
        self.assertIsNone(timing["suggested"])
        self.assertIsNone(timing["samples_per_symbol"])
        self.assertIn("No symbol rate was found", timing["summary"])


class ScanToolTests(unittest.TestCase):
    def test_auto_measures_the_rate_and_prepares_with_it(self):
        output = StringIO()
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(output):
            code = scan_recording.main(
                [str(EXAMPLE), "--model", "demo", "--symbol-rate", "auto", "--output-dir", folder]
            )
        self.assertEqual(code, 0)
        text = output.getvalue()
        self.assertIn("about 125 times per second", text)
        self.assertIn("Resampled by 2/1", text)
        self.assertRegex(text, r"QPSK (2[6-9]|3\d)")


if __name__ == "__main__":
    unittest.main()
