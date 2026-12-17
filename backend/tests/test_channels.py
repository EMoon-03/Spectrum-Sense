"""The training channels: pulse shapes, part-filled bands, and a wandering
carrier, and the symbol-instant features and per-condition fits that let the
model learn them without accepting signals of other types."""

import unittest

import numpy as np

from signal_config import (
    BAND_FILL_RANGE,
    FEATURE_NAMES,
    MIN_CONDITION_WINDOWS,
    PHASE_WANDER_RANGE,
    RECTANGULAR,
    ROLLOFF_RANGE,
    ROOT_RAISED_COSINE,
    SAMPLES_PER_SYMBOL,
    SAMPLES_PER_WINDOW,
)
from spectrum_sense import (
    TEXTBOOK,
    Channel,
    band_noise,
    build_demo_model,
    draw_channel,
    extract_features,
    fit_novelty,
    generate_capture,
    generate_probe_capture,
    make_dataset,
    novelty_distance,
    root_raised_cosine,
    symbol_instant_features,
    window_conditions,
)

SPREAD = FEATURE_NAMES.index("symbol-instant amplitude spread")
TWO_PHASE = FEATURE_NAMES.index("two-phase steps at symbol instants")
FOUR_PHASE = FEATURE_NAMES.index("four-phase steps at symbol instants")
FOURTH_LINE = FEATURE_NAMES.index("fourth-power line")


class PulseTests(unittest.TestCase):
    def test_unit_energy_and_symmetric(self):
        for rolloff in (0.2, 0.25, 0.35, 0.5, 1.0):
            with self.subTest(rolloff=rolloff):
                taps = root_raised_cosine(rolloff)
                self.assertEqual(len(taps) % 2, 1)
                self.assertAlmostEqual(float(np.sum(taps**2)), 1.0)
                np.testing.assert_allclose(taps, taps[::-1], atol=1e-12)
                self.assertTrue(np.isfinite(taps).all())

    def test_two_of_them_make_a_pulse_without_intersymbol_interference(self):
        # A root-raised-cosine pulse through its matched filter is a raised
        # cosine: 1 at its own symbol instant and about 0 at every other one.
        for rolloff in (0.25, 0.5, 1.0):
            with self.subTest(rolloff=rolloff):
                taps = root_raised_cosine(rolloff, span_symbols=16)
                both = np.convolve(taps, taps)
                instants = both[len(both) // 2 :: SAMPLES_PER_SYMBOL]
                self.assertAlmostEqual(float(instants[0]), 1.0, places=6)
                self.assertLess(float(np.max(np.abs(instants[1:]))), 0.02)

    def test_singular_points_are_finite(self):
        # t = 1 / (4 rolloff) falls on a sample for these roll-offs.
        for rolloff in (0.25, 0.5, 1.0):
            self.assertTrue(np.isfinite(root_raised_cosine(rolloff)).all())

    def test_invalid_rolloff_is_rejected(self):
        for rolloff in (0.0, -0.1, 1.5):
            with self.subTest(rolloff=rolloff), self.assertRaises(ValueError):
                root_raised_cosine(rolloff)


class BandNoiseTests(unittest.TestCase):
    def test_unit_power_inside_the_band_only(self):
        rng = np.random.default_rng(1)
        for fill in (0.4, 0.5, 0.8):
            with self.subTest(fill=fill):
                noise = band_noise(rng, 4096, fill)
                self.assertAlmostEqual(float(np.mean(np.abs(noise) ** 2)), 1.0)
                spectrum = np.abs(np.fft.fft(noise)) ** 2
                outside = np.abs(np.fft.fftfreq(4096)) > fill / 2
                self.assertLess(spectrum[outside].sum(), 1e-12 * spectrum.sum())

    def test_a_full_band_is_white_noise(self):
        noise = band_noise(np.random.default_rng(2), 1024, 1.0)
        expected = band_noise(np.random.default_rng(2), 1024, 2.0)
        np.testing.assert_array_equal(noise, expected)
        lag_one = np.mean(noise[1:] * np.conj(noise[:-1]))
        self.assertLess(abs(lag_one), 0.1)


class ChannelTests(unittest.TestCase):
    def test_the_default_channel_is_the_textbook_one(self):
        self.assertEqual(TEXTBOOK, Channel())
        self.assertEqual(TEXTBOOK.pulse, RECTANGULAR)
        self.assertEqual((TEXTBOOK.band_fill, TEXTBOOK.noise_center, TEXTBOOK.phase_wander_deg), (1.0, 0.0, 0.0))
        rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
        np.testing.assert_array_equal(
            generate_capture("QPSK", rng_a, 2)[0], generate_capture("QPSK", rng_b, 2, channel=TEXTBOOK)[0]
        )

    def test_condition_names(self):
        shaped = Channel(ROOT_RAISED_COSINE, 0.35, 0.5, 0.05, 4.0)
        self.assertEqual(shaped.condition("QPSK"), "root-raised-cosine pulses, part-filled band")
        self.assertEqual(shaped.condition("noise"), "part-filled band")
        self.assertEqual(TEXTBOOK.condition("BPSK"), "rectangular pulses, full band")
        self.assertEqual(TEXTBOOK.condition("noise"), "full band")

    def test_drawn_channels_stay_in_their_ranges(self):
        rng = np.random.default_rng(4)
        channels = [draw_channel(rng) for _ in range(400)]
        shaped = [c for c in channels if c.pulse == ROOT_RAISED_COSINE]
        part = [c for c in channels if c.band_fill < 1]
        wandering = [c for c in channels if c.phase_wander_deg > 0]
        # Each setting keeps its textbook value in about half of the captures.
        for group in (shaped, part, wandering):
            self.assertTrue(150 <= len(group) <= 250, len(group))
        for channel in shaped:
            self.assertTrue(ROLLOFF_RANGE[0] <= channel.rolloff <= ROLLOFF_RANGE[1])
        for channel in channels:
            self.assertTrue(PHASE_WANDER_RANGE[0] <= channel.phase_wander_deg <= PHASE_WANDER_RANGE[1])
            if channel.band_fill < 1:
                self.assertTrue(BAND_FILL_RANGE[0] <= channel.band_fill < BAND_FILL_RANGE[1])
                # The signal's main lobe stays inside the noise.
                reach = (1 + channel.rolloff) / 2 if channel.pulse == ROOT_RAISED_COSINE else 1.0
                room = max(channel.band_fill / 2 - reach / SAMPLES_PER_SYMBOL, 0.0)
                self.assertLessEqual(abs(channel.noise_center), room + 1e-12)
            else:
                self.assertEqual(channel.noise_center, 0.0)
        self.assertEqual(draw_channel(np.random.default_rng(5)), draw_channel(np.random.default_rng(5)))

    def test_captures_through_any_channel_are_unit_power_and_reproducible(self):
        for label in ("noise", "BPSK", "QPSK"):
            for seed in range(6):
                with self.subTest(label=label, seed=seed):
                    channel = draw_channel(np.random.default_rng(seed))
                    first, snr, _ = generate_capture(label, np.random.default_rng(seed), 3, channel=channel)
                    again, _, _ = generate_capture(label, np.random.default_rng(seed), 3, channel=channel)
                    np.testing.assert_array_equal(first, again)
                    self.assertEqual(first.shape, (3, SAMPLES_PER_WINDOW))
                    self.assertAlmostEqual(float(np.mean(np.abs(first) ** 2)), 1.0)
                    self.assertEqual(snr is None, label == "noise")

    def test_part_band_noise_lies_around_the_carrier_plus_its_center(self):
        channel = Channel(band_fill=0.4, noise_center=0.1)
        windows, _, offset = generate_capture(
            "noise", np.random.default_rng(6), 4, freq_offset_override=0.005, channel=channel
        )
        spectrum = np.abs(np.fft.fft(windows.ravel())) ** 2
        frequencies = np.fft.fftfreq(windows.size)
        centroid = float(np.sum(frequencies * spectrum) / np.sum(spectrum))
        self.assertAlmostEqual(centroid, offset + 0.1, places=2)
        inside = np.abs(frequencies - (offset + 0.1)) <= 0.2 + 1e-3
        self.assertGreater(spectrum[inside].sum(), 0.999 * spectrum.sum())

    def test_shaped_pulses_occupy_less_band_than_rectangular_ones(self):
        def occupied(channel):
            windows, _, _ = generate_capture(
                "QPSK", np.random.default_rng(7), 4, snr_db_override=60, freq_offset_override=0.0,
                channel=channel,
            )
            spectrum = np.abs(np.fft.fft(windows.ravel())) ** 2
            inside = np.abs(np.fft.fftfreq(windows.size)) <= (1 + 0.35) / (2 * SAMPLES_PER_SYMBOL)
            return float(spectrum[inside].sum() / spectrum.sum())

        self.assertGreater(occupied(Channel(ROOT_RAISED_COSINE, 0.35)), 0.995)
        self.assertLess(occupied(TEXTBOOK), 0.9)

    def test_probes_take_a_channel_too(self):
        channel = Channel(ROOT_RAISED_COSINE, 0.5, 0.6, 0.02, 3.0)
        first = generate_probe_capture("8PSK", np.random.default_rng(8), 2, snr_db=8, channel=channel)
        again = generate_probe_capture("8PSK", np.random.default_rng(8), 2, snr_db=8, channel=channel)
        np.testing.assert_array_equal(first, again)
        self.assertAlmostEqual(float(np.mean(np.abs(first) ** 2)), 1.0)


class SymbolInstantFeatureTests(unittest.TestCase):
    def features(self, kind, channel=TEXTBOOK, snr_db=20.0, seed=9, count=20):
        rng = np.random.default_rng(seed)
        if kind in ("BPSK", "QPSK"):
            windows = [generate_capture(kind, rng, 1, snr_db_override=snr_db, channel=channel)[0][0] for _ in range(count)]
        else:
            windows = [generate_probe_capture(kind, rng, 1, snr_db=snr_db, channel=channel)[0] for _ in range(count)]
        return np.vstack([extract_features(window) for window in windows])

    def test_each_feature_reads_the_signal_it_is_meant_to(self):
        shaped = Channel(ROOT_RAISED_COSINE, 0.35)
        for channel in (TEXTBOOK, shaped):
            with self.subTest(pulse=channel.pulse):
                bpsk = self.features("BPSK", channel).mean(axis=0)
                qpsk = self.features("QPSK", channel).mean(axis=0)
                eight = self.features("8PSK", channel).mean(axis=0)
                qam = self.features("16-QAM", channel).mean(axis=0)
                # BPSK steps by 0 or 180 degrees; QPSK by multiples of 90; 8PSK by neither.
                self.assertGreater(bpsk[TWO_PHASE], 0.8)
                self.assertGreater(bpsk[FOUR_PHASE], 0.6)
                self.assertLess(qpsk[TWO_PHASE], 0.2)
                self.assertGreater(qpsk[FOUR_PHASE], 0.6)
                self.assertLess(eight[FOUR_PHASE], 0.2)
                # 16-QAM has three amplitudes at its symbol instants; PSK has one.
                self.assertGreater(qam[SPREAD], qpsk[SPREAD] + 0.15)
                self.assertLess(max(bpsk[SPREAD], qpsk[SPREAD], eight[SPREAD]), 0.2)

    def test_a_wandering_carrier_weakens_the_line_but_not_the_steps(self):
        # The fourth-power line needs a steady carrier over the whole window;
        # a step between neighboring symbols does not. This is what the bundled
        # satellite recording showed (README, "What the recording taught").
        steady = self.features("QPSK", Channel(ROOT_RAISED_COSINE, 0.35), snr_db=12).mean(axis=0)
        wandering = self.features(
            "QPSK", Channel(ROOT_RAISED_COSINE, 0.35, phase_wander_deg=8.0), snr_db=12
        ).mean(axis=0)
        self.assertLess(wandering[FOURTH_LINE], 0.6 * steady[FOURTH_LINE])
        self.assertGreater(wandering[FOUR_PHASE], 0.75 * steady[FOUR_PHASE])

    def test_wrong_timing_shows_in_the_amplitude_spread(self):
        # QPSK at 4 samples per symbol: the model reads two symbols as one.
        rng = np.random.default_rng(10)
        symbols = (rng.choice((-1.0, 1.0), 300) + 1j * rng.choice((-1.0, 1.0), 300)) / np.sqrt(2)
        four = np.repeat(symbols, 4)[:SAMPLES_PER_WINDOW]
        eight = np.repeat(symbols, 8)[:SAMPLES_PER_WINDOW]
        self.assertGreater(extract_features(four)[SPREAD], extract_features(eight)[SPREAD] + 0.2)

    def test_short_windows_give_zeros_not_errors(self):
        for length in (SAMPLES_PER_SYMBOL + 1, 15):
            with self.subTest(length=length):
                np.testing.assert_array_equal(symbol_instant_features(np.ones(length, dtype=complex)), np.zeros(3))
        self.assertTrue(np.isfinite(symbol_instant_features(np.ones(64, dtype=complex))).all())


class ConditionFitTests(unittest.TestCase):
    def clouds(self, per_cloud):
        rng = np.random.default_rng(11)
        near = rng.standard_normal((per_cloud, 2)) * 0.1
        far = rng.standard_normal((per_cloud, 2)) * 0.1 + (10.0, 0.0)
        features = np.vstack([near, far])
        labels = np.array(["a"] * (2 * per_cloud))
        conditions = np.array(["near"] * per_cloud + ["far"] * per_cloud)
        return features, labels, conditions

    def test_a_class_with_two_conditions_is_fitted_twice(self):
        features, labels, conditions = self.clouds(MIN_CONDITION_WINDOWS)
        together = fit_novelty(features, labels)
        apart = fit_novelty(features, labels, conditions=conditions)
        self.assertEqual((together.classes, together.conditions), (("a",), ()))
        self.assertEqual(apart.classes, ("a", "a"))
        self.assertEqual(apart.conditions, ("far", "near"))
        # The point between the clouds is inside one loose fit and far from
        # both tight ones: this is what keeps other signal types out.
        between = np.array([[5.0, 0.0]])
        self.assertLess(novelty_distance(together, between)[0], 2.0)
        self.assertGreater(novelty_distance(apart, between)[0], 10.0)

    def test_too_few_windows_fall_back_to_one_fit_per_class(self):
        features, labels, conditions = self.clouds(MIN_CONDITION_WINDOWS - 1)
        model = fit_novelty(features, labels, conditions=conditions)
        self.assertEqual((model.classes, model.conditions), (("a",), ()))

    def test_the_dataset_names_each_capture_s_condition(self):
        windows, labels, groups, _, manifest = make_dataset(np.random.default_rng(12), 12, 2)
        conditions = window_conditions(manifest, groups)
        self.assertEqual(len(conditions), len(windows))
        for label, condition in zip(labels, conditions):
            self.assertEqual("pulses" in condition, label != "noise")
            self.assertTrue(condition.endswith(("full band", "part-filled band")))
        self.assertEqual({item["condition"] for item in manifest if item["label"] == "noise"},
                         {"full band", "part-filled band"})


class DemoModelFitTests(unittest.TestCase):
    def test_the_app_s_model_fits_each_class_once(self):
        # One fit per training condition is an option fit_novelty keeps for
        # tools/compare_training.py, which measured that it does not help.
        novelty = build_demo_model(captures_per_class=40, probe_snrs_db=()).model.novelty
        self.assertEqual(novelty.classes, ("BPSK", "QPSK", "noise"))
        self.assertEqual(novelty.conditions, ())


if __name__ == "__main__":
    unittest.main()
