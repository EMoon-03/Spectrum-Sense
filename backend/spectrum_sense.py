"""Generate simple synthetic I/Q captures and evaluate an RF/ML baseline.

Each capture is independent; several windows from one capture form one group.
All figures and metrics are written under --output-dir (default: results/).
The app also uses this module's "uncertain" check and whole-file classification.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np
from sklearn.covariance import ShrunkCovariance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from signal_config import (
    BAND_FILL_RANGE,
    CALIBRATION_FRACTION,
    CLASSES,
    COVARIANCE_SHRINKAGE,
    DISTANCE_PERCENTILE,
    FREQ_OFFSET_RANGE,
    MATCHED_FILTER_ROLLOFF,
    MATCHED_FILTER_SPAN_SYMBOLS,
    MIN_CONDITION_WINDOWS,
    MIN_TOP_SCORE,
    NOT_CLASSIFIABLE,
    PART_BAND_SHARE,
    PHASE_WANDER_RANGE,
    PROBE_KINDS,
    PULSE_SPAN_SYMBOLS,
    REASON_CLOSE_SCORES,
    REASON_UNFAMILIAR,
    RECTANGULAR,
    ROLLOFF_RANGE,
    ROOT_RAISED_COSINE,
    SAMPLES_PER_SYMBOL,
    SAMPLES_PER_WINDOW,
    SHAPED_SHARE,
    SNR_DB_RANGE,
    UNCERTAIN,
    WANDER_SHARE,
)


def complex_gaussian(rng: np.random.Generator, size: int) -> np.ndarray:
    """Unit-power circularly symmetric complex Gaussian noise."""
    return (rng.standard_normal(size) + 1j * rng.standard_normal(size)) / np.sqrt(2)


def root_raised_cosine(
    rolloff: float, span_symbols: int = PULSE_SPAN_SYMBOLS, samples_per_symbol: int = SAMPLES_PER_SYMBOL
) -> np.ndarray:
    """Unit-energy root-raised-cosine pulse, span_symbols long (an odd number
    of taps, centered). rolloff is the excess bandwidth, above 0 and at most 1."""
    if not 0 < rolloff <= 1:
        raise ValueError("The roll-off must be above 0 and at most 1.")
    half = span_symbols * samples_per_symbol // 2
    t = np.arange(-half, half + 1) / samples_per_symbol
    taps = np.empty_like(t)
    # The general formula divides by zero at t = 0 and t = +-1 / (4 rolloff).
    center = np.isclose(t, 0.0)
    corner = np.isclose(np.abs(t), 1 / (4 * rolloff))
    rest = ~(center | corner)
    taps[center] = 1 - rolloff + 4 * rolloff / np.pi
    taps[corner] = (rolloff / np.sqrt(2)) * (
        (1 + 2 / np.pi) * np.sin(np.pi / (4 * rolloff))
        + (1 - 2 / np.pi) * np.cos(np.pi / (4 * rolloff))
    )
    u = t[rest]
    taps[rest] = (
        np.sin(np.pi * u * (1 - rolloff)) + 4 * rolloff * u * np.cos(np.pi * u * (1 + rolloff))
    ) / (np.pi * u * (1 - (4 * rolloff * u) ** 2))
    return taps / np.sqrt(np.sum(taps**2))


def band_noise(rng: np.random.Generator, size: int, fill: float) -> np.ndarray:
    """Unit-power complex Gaussian noise that fills only the share `fill` of
    the band, centered on 0: what a receiver's filter, or resampling to a
    higher rate, leaves of white noise. fill = 1 is complex_gaussian."""
    noise = complex_gaussian(rng, size)
    if fill >= 1:
        return noise
    spectrum = np.fft.fft(noise)
    spectrum[np.abs(np.fft.fftfreq(size)) > fill / 2] = 0
    noise = np.fft.ifft(spectrum)
    return noise / np.sqrt(np.mean(np.abs(noise) ** 2))


@dataclass(frozen=True)
class Channel:
    """What a capture's signal passes through besides white noise and a
    carrier offset. The defaults are the textbook case: rectangular pulses,
    noise across the whole band, and a steady carrier phase."""

    pulse: str = RECTANGULAR
    rolloff: float = 0.0  # excess bandwidth of root-raised-cosine pulses
    band_fill: float = 1.0  # share of the band that holds noise
    noise_center: float = 0.0  # middle of that share relative to the carrier, cycles per sample
    phase_wander_deg: float = 0.0  # spread of the carrier phase's random walk, degrees per symbol

    def condition(self, label: str) -> str:
        """The training condition this channel puts a capture of `label` in:
        the pulse shape (signals only) and whether noise fills the band."""
        band = "full band" if self.band_fill >= 1 else "part-filled band"
        return band if label == "noise" else f"{self.pulse} pulses, {band}"


TEXTBOOK = Channel()


def draw_channel(rng: np.random.Generator) -> Channel:
    """A random channel for one training capture, each setting drawn from its
    range in signal_config: the pulse shape and roll-off, whether noise fills
    the band and where the signal lies in it, and how the carrier phase wanders."""
    shaped = rng.random() < SHAPED_SHARE
    rolloff = float(rng.uniform(*ROLLOFF_RANGE)) if shaped else 0.0
    fill, center = 1.0, 0.0
    if rng.random() < PART_BAND_SHARE:
        fill = float(rng.uniform(*BAND_FILL_RANGE))
        # Keep the signal's main lobe inside the noise: a rectangular pulse's
        # reaches one symbol rate from the carrier, a shaped pulse's less.
        reach = (1 + rolloff) / 2 if shaped else 1.0
        room = max(fill / 2 - reach / SAMPLES_PER_SYMBOL, 0.0)
        center = float(rng.uniform(-room, room))
    wander = float(rng.uniform(*PHASE_WANDER_RANGE)) if rng.random() < WANDER_SHARE else 0.0
    return Channel(ROOT_RAISED_COSINE if shaped else RECTANGULAR, rolloff, fill, center, wander)


def generate_capture(
    label: str,
    rng: np.random.Generator,
    windows: int,
    *,
    snr_db_override: float | None = None,
    freq_offset_override: float | None = None,
    channel: Channel = TEXTBOOK,
) -> tuple[np.ndarray, float | None, float]:
    """Make one continuous capture and return windows, SNR, and frequency offset.

    With the default channel the transmitter is the textbook one: repeated
    ideal symbols and white noise. make_dataset passes a drawn Channel for
    each training capture instead.
    """
    n = windows * SAMPLES_PER_WINDOW
    offset = float(
        rng.uniform(*FREQ_OFFSET_RANGE)
        if freq_offset_override is None
        else freq_offset_override
    )
    snr_db = (
        None
        if label == "noise"
        else float(rng.uniform(*SNR_DB_RANGE) if snr_db_override is None else snr_db_override)
    )

    if label == "noise":
        samples = _noise(rng, n, offset, channel)
    else:
        n_symbols = n // SAMPLES_PER_SYMBOL + 2
        i = rng.choice((-1.0, 1.0), size=n_symbols)
        if label == "BPSK":
            symbols = i.astype(complex)
        elif label == "QPSK":
            q = rng.choice((-1.0, 1.0), size=n_symbols)
            symbols = (i + 1j * q) / np.sqrt(2)
        else:
            raise ValueError(f"Unknown class: {label}")
        samples = _transmit(symbols, rng, n, offset, snr_db, channel)

    # Keep power from trivially revealing the label/SNR.
    samples = samples / np.sqrt(np.mean(np.abs(samples) ** 2))
    return samples.reshape(windows, SAMPLES_PER_WINDOW), snr_db, offset


def _noise(rng: np.random.Generator, n: int, offset: float, channel: Channel) -> np.ndarray:
    """Unit-power noise for the channel: white, or filling part of the band
    around a point channel.noise_center from the carrier."""
    if channel.band_fill >= 1:
        return complex_gaussian(rng, n)
    center = offset + channel.noise_center
    return band_noise(rng, n, channel.band_fill) * np.exp(2j * np.pi * center * np.arange(n))


def _shaped(symbols: np.ndarray, rolloff: float) -> np.ndarray:
    """The symbols as unit-power root-raised-cosine pulses, one symbol every
    SAMPLES_PER_SYMBOL samples. The symbol sequence is treated as periodic, so
    the first and last samples are as well shaped as the middle ones."""
    impulses = np.zeros(len(symbols) * SAMPLES_PER_SYMBOL, dtype=complex)
    impulses[::SAMPLES_PER_SYMBOL] = symbols
    taps = root_raised_cosine(rolloff)
    kernel = np.zeros(len(impulses))
    reach = min(len(taps) // 2, (len(impulses) - 1) // 2)
    middle = len(taps) // 2
    kernel[: reach + 1] = taps[middle : middle + reach + 1]
    kernel[len(kernel) - reach :] = taps[middle - reach : middle]
    signal = np.fft.ifft(np.fft.fft(impulses) * np.fft.fft(kernel))
    return signal / np.sqrt(np.mean(np.abs(signal) ** 2))


def _transmit(
    symbols: np.ndarray,
    rng: np.random.Generator,
    n: int,
    offset: float,
    snr_db: float,
    channel: Channel = TEXTBOOK,
) -> np.ndarray:
    """Shape unit-power symbols into pulses, apply random timing and carrier
    phase, the carrier offset, any phase wander, and noise at snr_db; return n
    samples before normalization."""
    start = int(rng.integers(0, SAMPLES_PER_SYMBOL))
    if channel.pulse == RECTANGULAR:
        signal = np.repeat(symbols, SAMPLES_PER_SYMBOL)[start : start + n]
    else:
        signal = _shaped(symbols, channel.rolloff)[start : start + n]
    phase = float(rng.uniform(0, 2 * np.pi))
    signal = signal * np.exp(1j * (phase + 2 * np.pi * offset * np.arange(n)))
    if channel.phase_wander_deg:
        # A random walk whose steps add up to phase_wander_deg over one symbol.
        steps = rng.standard_normal(n) * np.radians(channel.phase_wander_deg)
        signal = signal * np.exp(1j * np.cumsum(steps) / np.sqrt(SAMPLES_PER_SYMBOL))
    noise = _noise(rng, n, offset, channel)
    # Unit signal power. SNR sets the noise power relative to the signal.
    return signal + noise * 10 ** (-snr_db / 20)


def generate_probe_capture(
    kind: str,
    rng: np.random.Generator,
    windows: int,
    *,
    snr_db: float,
    freq_offset_override: float | None = None,
    channel: Channel = TEXTBOOK,
) -> np.ndarray:
    """Windows of a signal type the model never saw: 8PSK, 16-QAM, or an
    unmodulated tone, with the same impairments and power normalization as
    generate_capture. Probes only test the "uncertain" answer; never train on them.
    """
    if kind not in PROBE_KINDS:
        raise ValueError(f"Unknown probe type: {kind}")
    n = windows * SAMPLES_PER_WINDOW
    offset = float(
        rng.uniform(*FREQ_OFFSET_RANGE)
        if freq_offset_override is None
        else freq_offset_override
    )
    n_symbols = n // SAMPLES_PER_SYMBOL + 2
    if kind == "8PSK":
        symbols = np.exp(2j * np.pi * rng.integers(0, 8, size=n_symbols) / 8)
    elif kind == "16-QAM":
        levels = np.array((-3.0, -1.0, 1.0, 3.0))
        # The 4 x 4 grid has average power 10; dividing by sqrt(10) gives unit power.
        symbols = (rng.choice(levels, n_symbols) + 1j * rng.choice(levels, n_symbols)) / np.sqrt(10)
    else:
        symbols = np.ones(n_symbols, dtype=complex)
    samples = _transmit(symbols, rng, n, offset, float(snr_db), channel)
    samples = samples / np.sqrt(np.mean(np.abs(samples) ** 2))
    return samples.reshape(windows, SAMPLES_PER_WINDOW)


# line_strength refines every peak of the zero-padded spectrum within this
# share of the highest one: a peak sampled off its top reads at most about
# 2.6% low, so a lower peak cannot be the strongest line.
LINE_CANDIDATE_SHARE = 0.97
# Newton steps stop once a step moves the frequency less than this, in cycles
# per sample over the window's length; the line's top is then exact to ~1e-12.
_NEWTON_TOLERANCE = 1e-7
_NEWTON_STEPS = 4


def line_strength(x: np.ndarray) -> float:
    """The strongest spectral line in x: the largest |mean(x * exp(-2j pi f k))|
    over every frequency f, 1 for a constant and near 0 for white noise.

    A spectrum zero-padded to four times the length finds the peaks; a
    parabola through each peak's three bins estimates where its top lies,
    and Newton steps on the exact spectrum move there. A plain FFT peak would
    read up to 2.6% low when the line falls between bins, so the value would
    change with a frequency shift; this one does not.
    """
    x = np.asarray(x, dtype=np.complex128)
    n = len(x)
    n_fft = 4 * n
    coarse = np.abs(np.fft.fft(x, n_fft))
    left, right = np.roll(coarse, 1), np.roll(coarse, -1)
    highest = float(coarse.max())
    peaks = np.flatnonzero(
        (coarse >= left) & (coarse >= right) & (coarse >= LINE_CANDIDATE_SHARE * highest)
    )
    # Centered sample times keep the derivatives below well conditioned.
    rate = -2j * np.pi * (np.arange(n) - (n - 1) / 2)
    best = highest
    for peak in peaks:
        curve = left[peak] - 2 * coarse[peak] + right[peak]
        frequency = (peak + (0.5 * (left[peak] - right[peak]) / curve if curve < 0 else 0.0)) / n_fft
        turn = x * np.exp(rate * frequency)
        for _ in range(_NEWTON_STEPS):
            # Newton's method on |X(f)|^2, whose maximum is the line's top.
            value, slope, bend = turn.sum(), (rate * turn).sum(), (rate**2 * turn).sum()
            curvature = abs(slope) ** 2 + (np.conj(value) * bend).real
            if curvature >= 0:
                break
            step = (np.conj(value) * slope).real / curvature
            frequency -= step
            turn = x * np.exp(rate * frequency)
            if abs(step) * n < _NEWTON_TOLERANCE:
                break
        best = max(best, float(abs(turn.sum())))
    return best / n


_MATCHED_FILTER = root_raised_cosine(MATCHED_FILTER_ROLLOFF, MATCHED_FILTER_SPAN_SYMBOLS)


def symbol_instant_features(window: np.ndarray) -> np.ndarray:
    """Three features measured where a receiver would read the symbols, from a
    unit-power window: the amplitude's spread there, and whether the phase
    steps from one symbol to the next are 0 or 180 degrees, or multiples of 90.

    The window is first moved to its own mean frequency, the angle of its
    lag-1 correlation, so a frequency shift changes nothing; then a fixed
    root-raised-cosine filter removes the noise outside the signal's band, and
    the timing with the most power is taken as the symbol instants. No carrier
    phase is needed: the amplitude ignores it, and a step between neighboring
    symbols cancels it, which also makes the steps robust to a slowly wandering
    carrier where a spectral line of the whole window is not. Windows too
    short to hold two symbols clear of the filter's edges give zeros.
    """
    lag_one = np.mean(window[1:] * np.conj(window[:-1]))
    centered = window * np.exp(-1j * np.angle(lag_one) * np.arange(len(window)))
    reach = len(_MATCHED_FILTER) // 2
    filtered = np.convolve(centered, _MATCHED_FILTER)[reach : reach + len(centered)]
    edge = min(reach, (len(filtered) - 2 * SAMPLES_PER_SYMBOL) // 2)
    if edge > 0:
        filtered = filtered[edge : len(filtered) - edge]
    count = len(filtered) // SAMPLES_PER_SYMBOL
    if count < 2:
        return np.zeros(3)
    grid = filtered[: count * SAMPLES_PER_SYMBOL].reshape(count, SAMPLES_PER_SYMBOL)
    instants = grid[:, int(np.argmax(np.mean(np.abs(grid) ** 2, axis=0)))]
    amplitude = np.abs(instants)
    mean = float(np.mean(amplitude))
    if mean == 0:
        return np.zeros(3)
    steps = instants[1:] * np.conj(instants[:-1])
    steps = steps / np.maximum(np.abs(steps), np.finfo(float).tiny)
    return np.array(
        [
            float(np.std(amplitude)) / mean,
            float(np.abs(np.mean(steps**2))),
            float(np.abs(np.mean(steps**4))),
        ]
    )


def extract_features(window: np.ndarray) -> np.ndarray:
    """Amplitude-, phase-, and frequency-shift-invariant features of a finite,
    nonzero I/Q window, in signal_config.FEATURES order.

    Invalid windows raise ValueError; the caller's samples are left unchanged.
    """
    window = np.asarray(window, dtype=np.complex128)
    if window.ndim != 1 or window.size <= SAMPLES_PER_SYMBOL:
        raise ValueError(
            f"Provide a one-dimensional window of at least {SAMPLES_PER_SYMBOL + 1} samples."
        )
    if not np.isfinite(window).all():
        raise ValueError("The I/Q window must contain only finite values.")

    # Scale components separately: complex magnitude can overflow near float64's
    # maximum, and complex division can overflow for subnormal scale factors.
    scale = max(np.max(np.abs(window.real)), np.max(np.abs(window.imag)))
    if scale == 0:
        raise ValueError(
            "The I/Q window contains only zeros. Choose a window with nonzero samples."
        )
    normalized = np.empty_like(window)
    normalized.real = window.real / scale
    normalized.imag = window.imag / scale
    normalized /= np.sqrt(np.mean(np.abs(normalized) ** 2))
    window = normalized

    power = np.mean(np.abs(window) ** 2)
    amplitude = np.abs(window)
    # A carrier offset f puts a spectral line at 2f in window**2 for BPSK and
    # at 4f in window**4 for QPSK. Measuring the line wherever it lies needs no
    # carrier estimate: an estimate off by half a thousandth of a cycle per
    # sample turns window**2 a full cycle over 1,024 samples, and averaging it
    # would wash the line out.
    squared_line = line_strength(window**2)
    fourth_line = line_strength(window**4)
    # Correlation magnitudes ignore a constant carrier rotation, so none of
    # the features below needs the carrier removed either.
    lag_one = np.mean(window[1:] * np.conj(window[:-1]))
    # Symbol-spaced phase differences distinguish binary from quadrature
    # phase transitions while discarding a constant carrier phase.
    symbol_difference = window[SAMPLES_PER_SYMBOL:] * np.conj(
        window[:-SAMPLES_PER_SYMBOL]
    )
    features = np.array(
        [
            squared_line / power,
            fourth_line / power**2,
            float(np.std(amplitude) / np.mean(amplitude)),
            float(np.mean(amplitude**4) / power**2),
            np.abs(lag_one) / power,
            np.abs(np.mean(symbol_difference)) / power,
            np.abs(np.mean(symbol_difference**2)) / power**2,
            np.abs(np.mean(symbol_difference**4)) / power**4,
            *symbol_instant_features(window),
        ],
        dtype=float,
    )
    if not np.isfinite(features).all():
        raise ValueError("Could not compute finite features for this I/Q window.")
    return features


def make_dataset(
    rng: np.random.Generator, captures_per_class: int, windows: int, *, channel: Channel | None = None
):
    """Captures of every class with their labels, capture ids, SNRs, and a
    manifest. Each capture passes through its own drawn channel, or through
    `channel` when one is given (TEXTBOOK for the textbook-only training set)."""
    all_windows: list[np.ndarray] = []
    labels: list[str] = []
    groups: list[int] = []
    snrs: list[float] = []
    manifest: list[dict] = []
    capture_id = 0
    for label in CLASSES:
        for _ in range(captures_per_class):
            drawn = draw_channel(rng) if channel is None else channel
            capture_windows, snr_db, offset = generate_capture(label, rng, windows, channel=drawn)
            all_windows.extend(capture_windows)
            labels.extend([label] * windows)
            groups.extend([capture_id] * windows)
            snrs.extend([np.nan if snr_db is None else snr_db] * windows)
            signal = label != "noise"
            manifest.append(
                {
                    "capture_id": capture_id,
                    "label": label,
                    "snr_db": "" if snr_db is None else f"{snr_db:.2f}",
                    "frequency_offset_cycles_per_sample": f"{offset:.5f}",
                    "windows": windows,
                    "condition": drawn.condition(label),
                    "rolloff": f"{drawn.rolloff:.2f}" if signal and drawn.rolloff else "",
                    "band_fill": f"{drawn.band_fill:.2f}",
                    "phase_wander_deg_per_symbol": f"{drawn.phase_wander_deg:.2f}" if signal else "",
                }
            )
            capture_id += 1
    return np.asarray(all_windows), np.asarray(labels), np.asarray(groups), np.asarray(snrs), manifest


def window_conditions(manifest: Sequence[dict], groups: np.ndarray) -> np.ndarray:
    """Each window's training condition, from make_dataset's manifest and
    capture ids: what train_classifier fits each class by."""
    by_capture = {item["capture_id"]: item["condition"] for item in manifest}
    return np.asarray([by_capture[int(group)] for group in groups])


@dataclass(frozen=True, eq=False)
class NoveltyModel:
    """Means and inverse covariances of standardized features: one fit per
    class, as in the app's model, or one per class and training condition
    (the same class then appears several times in `classes`, with a different
    entry in `conditions`)."""

    classes: tuple[str, ...]  # the class of each fit
    means: np.ndarray  # (fits, features)
    precisions: np.ndarray  # (fits, features, features)
    conditions: tuple[str, ...] = ()  # each fit's training condition; empty when fitted per class


def fit_novelty(
    features: np.ndarray,
    labels: np.ndarray,
    shrinkage: float = COVARIANCE_SHRINKAGE,
    *,
    conditions: np.ndarray | None = None,
    min_condition_windows: int = MIN_CONDITION_WINDOWS,
) -> NoveltyModel:
    """Fit each class's mean and covariance, shrunk slightly toward a scaled
    identity so that it can always be inverted.

    A class trained under several conditions (pulse shapes, a full or
    part-filled band) is not one cloud of points, and one fit around all of
    them can be loose. With `conditions` (one per row), a class is fitted once
    per condition when every one of its conditions has at least
    min_condition_windows rows, and once otherwise. The app's model does not
    use this: tools/compare_training.py measures both, and with the
    symbol-instant features one fit per class flags the probes at least as
    often, so the simpler check stays.
    """
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels)
    conditions = None if conditions is None else np.asarray(conditions)
    names, kinds, fits = [], [], []
    for name in (str(item) for item in np.unique(labels)):
        rows = features[labels == name]
        if len(rows) < 2:
            raise ValueError(f"The class {name} needs at least two training windows.")
        parts = [("", rows)]
        if conditions is not None:
            of_class = conditions[labels == name]
            split = [(str(kind), rows[of_class == kind]) for kind in np.unique(of_class)]
            if len(split) > 1 and all(len(part) >= min_condition_windows for _, part in split):
                parts = split
        for kind, part in parts:
            names.append(name)
            kinds.append(kind)
            fits.append(ShrunkCovariance(shrinkage=shrinkage).fit(part))
    return NoveltyModel(
        tuple(names),
        np.array([fit.location_ for fit in fits]),
        np.array([fit.precision_ for fit in fits]),
        tuple(kinds) if any(kinds) else (),
    )


def novelty_distance(novelty: NoveltyModel, features: np.ndarray) -> np.ndarray:
    """Mahalanobis distance from each row of standardized features to the
    nearest class; large values mean the window is unlike the training data."""
    features = np.atleast_2d(np.asarray(features, dtype=float))
    offsets = features[:, None, :] - novelty.means[None, :, :]
    squared = np.einsum("nkd,kde,nke->nk", offsets, novelty.precisions, offsets)
    return np.sqrt(np.maximum(squared.min(axis=1), 0.0))


@dataclass(frozen=True)
class Decision:
    """The answer for one window: a class, or UNCERTAIN with a reason."""

    label: str
    reason: str | None  # None when a class was chosen
    leading: str  # the class with the highest score, even when uncertain
    top_score: float
    distance: float


def decide(
    classes: Sequence[str],
    scores: Sequence[float],
    distance: float,
    *,
    distance_threshold: float,
    min_top_score: float = MIN_TOP_SCORE,
) -> Decision:
    """Name the top-scoring class unless the window is far from every class
    (checked first) or its top score is low; then answer UNCERTAIN."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) == 0 or len(scores) != len(classes):
        raise ValueError("Provide one score for each class.")
    best = int(np.argmax(scores))
    leading, top_score, distance = str(classes[best]), float(scores[best]), float(distance)
    # A NaN distance fails this comparison, so it also counts as unfamiliar.
    if not distance <= distance_threshold:
        return Decision(UNCERTAIN, REASON_UNFAMILIAR, leading, top_score, distance)
    if top_score < min_top_score:
        return Decision(UNCERTAIN, REASON_CLOSE_SCORES, leading, top_score, distance)
    return Decision(leading, None, leading, top_score, distance)


@dataclass(frozen=True, eq=False)
class SignalClassifier:
    """The logistic-regression pipeline plus the checks behind "uncertain"."""

    pipeline: Pipeline
    novelty: NoveltyModel
    distance_threshold: float
    min_top_score: float = MIN_TOP_SCORE

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(str(name) for name in self.pipeline.classes_)


def classify_features(
    model: SignalClassifier, features: np.ndarray
) -> tuple[np.ndarray, list[Decision]]:
    """Scores (a row per window, in model.classes order) and a decision per
    window, using one predict_proba call for all rows."""
    features = np.atleast_2d(np.asarray(features, dtype=float))
    scores = model.pipeline.predict_proba(features)
    distances = novelty_distance(model.novelty, model.pipeline[0].transform(features))
    decisions = [
        decide(
            model.classes, row, distance,
            distance_threshold=model.distance_threshold, min_top_score=model.min_top_score,
        )
        for row, distance in zip(scores, distances)
    ]
    return scores, decisions


@dataclass(frozen=True, eq=False)
class FeatureEvidence:
    """Where one window's features lie, feature by feature (FEATURE_NAMES order).

    The distance shares split the squared distance to the nearest class
    exactly: the offset from that class's mean is whitened with the symmetric
    square root of its precision, which keeps each component as close as
    possible to its own feature, and the squared components sum to the squared
    distance. A feature can hold a large share with an ordinary-looking value
    when the value disagrees with the window's other features, so each feature
    also gets the value the nearest class's fit expects given the others, and
    the distance the window would have if only that feature took it. Shares
    say where the distance lies, not what caused it.
    """

    nearest: str  # the trained class the distance is measured to
    leading: str  # the highest-scoring class
    runner_up: str  # the second-highest-scoring class
    distance: float  # to the nearest class, as novelty_distance measures it
    values: np.ndarray  # the window's features
    expected: np.ndarray  # each feature's value given the others, under the nearest class's fit
    distance_shares: np.ndarray  # nonnegative; sum to 1 unless the distance is 0
    distance_if_expected: np.ndarray  # the distance with only that feature changed to expected
    score_push: np.ndarray  # log-odds each feature adds for leading over runner_up


def explain_features(model: SignalClassifier, features: np.ndarray) -> FeatureEvidence:
    """FeatureEvidence for one window's features. Explaining never changes a
    decision: the same scaler, class fits, and coefficients are only read."""
    features = np.asarray(features, dtype=float)
    if features.ndim != 1:
        raise ValueError("Provide the features of one window.")
    scaler, logistic = model.pipeline[0], model.pipeline[-1]
    standardized = scaler.transform(features[None, :])[0]
    novelty = model.novelty
    offsets = standardized[None, :] - novelty.means
    squared = np.einsum("kd,kde,ke->k", offsets, novelty.precisions, offsets)
    nearest = int(np.argmin(squared))
    offset, precision = offsets[nearest], novelty.precisions[nearest]
    total = max(float(squared[nearest]), 0.0)
    eigenvalues, eigenvectors = np.linalg.eigh(precision)
    root = (eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))) @ eigenvectors.T
    parts = (root @ offset) ** 2
    # For a Gaussian fit, the value of feature i that best fits the others
    # moves it by (P o)_i / P_ii, and lowers the squared distance by
    # (P o)_i ** 2 / P_ii.
    pulled, diagonal = precision @ offset, np.diag(precision)
    expected = standardized - pulled / diagonal
    remaining = np.maximum(total - pulled**2 / diagonal, 0.0)
    scores = model.pipeline.predict_proba(features[None, :])[0]
    leading, runner_up = (int(index) for index in np.argsort(scores)[::-1][:2])
    return FeatureEvidence(
        nearest=novelty.classes[nearest],
        leading=model.classes[leading],
        runner_up=model.classes[runner_up],
        distance=float(np.sqrt(total)),
        values=features,
        expected=scaler.inverse_transform(expected[None, :])[0],
        distance_shares=parts / parts.sum() if parts.sum() > 0 else np.zeros_like(parts),
        distance_if_expected=np.sqrt(remaining),
        score_push=(logistic.coef_[leading] - logistic.coef_[runner_up]) * standardized,
    )


def train_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int,
    conditions: np.ndarray | None = None,
) -> tuple[SignalClassifier, np.ndarray, np.ndarray]:
    """Fit on most training captures and set the distance threshold on the rest.

    No capture (group) is split between the two parts. `conditions` (one per
    row; see fit_novelty) makes the distance check fit each class once per
    training condition, an option the app's model does not use. Returns the
    model and the row indices used for fitting and for calibration.
    """
    features = np.asarray(features, dtype=float)
    labels, groups = np.asarray(labels), np.asarray(groups)
    fit_rows, calibration_rows = next(
        GroupShuffleSplit(n_splits=1, test_size=CALIBRATION_FRACTION, random_state=seed).split(
            features, labels, groups
        )
    )
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    pipeline.fit(features[fit_rows], labels[fit_rows])
    scaler = pipeline[0]
    novelty = fit_novelty(
        scaler.transform(features[fit_rows]),
        labels[fit_rows],
        conditions=None if conditions is None else np.asarray(conditions)[fit_rows],
    )
    calibration = novelty_distance(novelty, scaler.transform(features[calibration_rows]))
    threshold = float(np.percentile(calibration, DISTANCE_PERCENTILE))
    return SignalClassifier(pipeline, novelty, threshold), fit_rows, calibration_rows


def uncertain_rates(decisions: Sequence[Decision], truth: Sequence[str]) -> tuple[float, float]:
    """Share of known-class windows answered UNCERTAIN (false rejects) and the
    accuracy of the others (NaN if every window was uncertain)."""
    if len(decisions) == 0 or len(decisions) != len(truth):
        raise ValueError("Provide one true label for each decision.")
    answered = [
        (item.label, str(label)) for item, label in zip(decisions, truth) if item.label != UNCERTAIN
    ]
    rejected = (len(decisions) - len(answered)) / len(decisions)
    accuracy = (
        float(np.mean([guess == label for guess, label in answered])) if answered else float("nan")
    )
    return rejected, accuracy


def probe_flag_rates(
    model: SignalClassifier,
    rng: np.random.Generator,
    *,
    snr_db: float,
    captures: int,
    windows: int,
) -> dict[str, float]:
    """Share of probe windows (signal types never trained on) answered
    UNCERTAIN. Each probe capture passes through a channel drawn like a
    training capture's, so the probes differ from training in type alone."""
    rates = {}
    for kind in PROBE_KINDS:
        probe = np.vstack(
            [
                generate_probe_capture(
                    kind, rng, windows, snr_db=snr_db, channel=draw_channel(rng)
                )
                for _ in range(captures)
            ]
        )
        _, decisions = classify_features(model, np.vstack([extract_features(w) for w in probe]))
        rates[kind] = float(np.mean([item.label == UNCERTAIN for item in decisions]))
    return rates


@dataclass(frozen=True)
class GroupRates:
    """How the held-out windows of one group were answered."""

    group: str  # an SNR band of BPSK and QPSK windows, or noise, which has no SNR
    windows: int
    false_reject_rate: float  # answered "uncertain"
    accepted_accuracy: float  # of the other windows; NaN if every window was uncertain


def rates_by_snr(
    decisions: Sequence[Decision], truth: Sequence[str], snrs: Sequence[float], bands: int = 4
) -> tuple[GroupRates, ...]:
    """uncertain_rates for signal windows in equal SNR bands across SNR_DB_RANGE,
    then for noise windows, whose SNR is NaN. Empty groups are left out."""
    snrs, truth = np.asarray(snrs, dtype=float), np.asarray(truth)
    if not len(decisions) == len(truth) == len(snrs):
        raise ValueError("Provide one true label and one SNR for each decision.")
    edges = np.linspace(*SNR_DB_RANGE, bands + 1)
    signals = " and ".join(name for name in CLASSES if name != "noise")
    masks = [
        (f"{signals} at {lower:g} to {upper:g} dB SNR", (snrs >= lower) & (snrs < upper))
        for lower, upper in zip(edges[:-1], edges[1:])
    ]
    masks[-1] = (masks[-1][0], (snrs >= edges[-2]) & (snrs <= edges[-1]))
    masks.append(("Noise (no SNR)", np.isnan(snrs)))
    rates = []
    for group, mask in masks:
        if mask.any():
            chosen = [item for item, keep in zip(decisions, mask) if keep]
            rejected, accuracy = uncertain_rates(chosen, truth[mask])
            rates.append(GroupRates(group, int(mask.sum()), rejected, accuracy))
    return tuple(rates)


@dataclass(frozen=True, eq=False)
class DemoModel:
    """The app's model and the measurements shown with it."""

    model: SignalClassifier
    fit_captures: int
    calibration_captures: int
    test_captures: int
    test_windows: int
    test_accuracy: float  # always taking the top class
    false_reject_rate: float  # held-out known windows answered "uncertain"
    accepted_accuracy: float  # accuracy on the other held-out windows
    rates_by_snr: tuple[GroupRates, ...]  # the same two rates for groups of held-out windows
    probe_windows: int  # per probe type and SNR
    probe_flag_rates: dict[float, dict[str, float]]  # by SNR in dB, then probe type


def build_demo_model(
    seed: int = 42,
    captures_per_class: int = 200,
    windows: int = 4,
    *,
    probe_snrs_db: Sequence[float] = (5.0, 10.0),
    probe_captures: int = 25,
) -> DemoModel:
    """Train and calibrate on synthetic training captures, each through its
    own random channel (draw_channel), then measure the model on held-out
    captures and on a fixed set of probe signals.

    Held-out captures and probes are for reporting only; no setting is tuned on them.
    """
    rng = np.random.default_rng(seed)
    all_windows, labels, groups, snrs, _ = make_dataset(rng, captures_per_class, windows)
    train_idx, test_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(
            all_windows, labels, groups
        )
    )
    assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))
    features = np.vstack([extract_features(window) for window in all_windows])
    model, fit_rows, calibration_rows = train_classifier(
        features[train_idx], labels[train_idx], groups[train_idx], seed=seed
    )
    scores, decisions = classify_features(model, features[test_idx])
    top_class = np.asarray(model.classes)[np.argmax(scores, axis=1)]
    false_rejects, accepted_accuracy = uncertain_rates(decisions, labels[test_idx])
    probe_rng = np.random.default_rng(seed + 1)
    probe_rates = {
        float(snr_db): probe_flag_rates(
            model, probe_rng, snr_db=snr_db, captures=probe_captures, windows=windows
        )
        for snr_db in probe_snrs_db
    }
    return DemoModel(
        model=model,
        fit_captures=len(set(groups[train_idx][fit_rows])),
        calibration_captures=len(set(groups[train_idx][calibration_rows])),
        test_captures=len(set(groups[test_idx])),
        test_windows=len(test_idx),
        test_accuracy=float(np.mean(top_class == labels[test_idx])),
        false_reject_rate=false_rejects,
        accepted_accuracy=accepted_accuracy,
        rates_by_snr=rates_by_snr(decisions, labels[test_idx], snrs[test_idx]),
        probe_windows=probe_captures * windows,
        probe_flag_rates=probe_rates,
    )


@dataclass(frozen=True, eq=False)
class FileClassification:
    """Decisions for every complete window of one recording."""

    classes: tuple[str, ...]  # score column order
    starts: np.ndarray  # first sample of each window
    labels: tuple[str, ...]  # a class, UNCERTAIN, or NOT_CLASSIFIABLE
    reasons: tuple[str, ...]  # why a window is uncertain or not classifiable; "" otherwise
    scores: np.ndarray  # (windows, classes); NaN where not classifiable
    distances: np.ndarray  # NaN where not classifiable
    ignored_samples: int  # samples after the last complete window


def classify_recording(
    model: SignalClassifier, samples: np.ndarray, window_size: int = SAMPLES_PER_WINDOW
) -> FileClassification:
    """Decide every complete window. Windows whose features cannot be computed
    (for example all zeros) are NOT_CLASSIFIABLE instead of stopping the scan."""
    samples = np.asarray(samples, dtype=np.complex128)
    if samples.ndim != 1:
        raise ValueError("Provide a one-dimensional array of I/Q samples.")
    count = len(samples) // window_size
    if count == 0:
        raise ValueError(f"The recording needs at least {window_size:,} samples.")
    starts = np.arange(count) * window_size
    rows, valid, reasons = [], [], [""] * count
    for index, start in enumerate(starts):
        try:
            rows.append(extract_features(samples[start : start + window_size]))
            valid.append(index)
        except ValueError as exc:
            reasons[index] = str(exc)
    labels = [NOT_CLASSIFIABLE] * count
    scores = np.full((count, len(model.classes)), np.nan)
    distances = np.full(count, np.nan)
    if rows:
        valid_scores, decisions = classify_features(model, np.vstack(rows))
        scores[valid] = valid_scores
        for index, item in zip(valid, decisions):
            labels[index] = item.label
            reasons[index] = item.reason or ""
            distances[index] = item.distance
    return FileClassification(
        model.classes, starts, tuple(labels), tuple(reasons), scores, distances,
        len(samples) - count * window_size,
    )


def _display_classes(classes: Sequence[str]) -> tuple[str, ...]:
    """Classes in CLASSES order (noise, BPSK, QPSK), then any others."""
    return (
        *(name for name in CLASSES if name in classes),
        *(name for name in classes if name not in CLASSES),
    )


def decision_order(classes: Sequence[str] = CLASSES) -> tuple[str, ...]:
    """Display order: the classes, then UNCERTAIN and NOT_CLASSIFIABLE."""
    return (*_display_classes(classes), UNCERTAIN, NOT_CLASSIFIABLE)


def decision_counts(result: FileClassification) -> list[tuple[str, int]]:
    """Windows per decision in display order. NOT_CLASSIFIABLE is listed only
    when it occurs; the classes and UNCERTAIN are always listed."""
    counts = [(name, result.labels.count(name)) for name in decision_order(result.classes)]
    return [(name, count) for name, count in counts if count or name != NOT_CLASSIFIABLE]


def results_csv(result: FileClassification, extra: Sequence[tuple[str, str]] = ()) -> str:
    """Per-window results: window number, first sample, decision, reason, the
    distance to the nearest class, and a score per class (blank if not
    classifiable), then a column for each (name, value) in extra, such as how
    the recording was prepared, with the same value in every row."""
    names = _display_classes(result.classes)
    columns = [result.classes.index(name) for name in names]
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(
        ("window", "start_sample", "decision", "reason", "distance",
         *(f"score_{name}" for name in names), *(name for name, _ in extra))
    )
    for index, start in enumerate(result.starts):
        numbers = (result.distances[index], *result.scores[index, columns])
        writer.writerow(
            (index + 1, int(start), result.labels[index], result.reasons[index],
             *("" if np.isnan(value) else f"{value:.6g}" for value in numbers),
             *(value for _, value in extra))
        )
    return output.getvalue()


def plot_examples(windows: np.ndarray, labels: np.ndarray, output: Path) -> None:
    import matplotlib.pyplot as plt  # Imported here so the app does not load matplotlib.

    fig, axes = plt.subplots(len(CLASSES), 3, figsize=(13, 9), constrained_layout=True)
    for row, label in enumerate(CLASSES):
        x = windows[np.flatnonzero(labels == label)[0]]
        axes[row, 0].plot(x.real[:100], lw=0.8, label="I")
        axes[row, 0].plot(x.imag[:100], lw=0.8, label="Q")
        axes[row, 0].set(ylabel=label, title="First 100 I/Q samples", xlabel="sample")
        axes[row, 0].legend(fontsize=8)
        axes[row, 1].scatter(x.real[::3], x.imag[::3], s=3, alpha=0.35)
        axes[row, 1].set(title="Received I/Q plane", xlabel="I", ylabel="Q")
        fft = np.fft.fftshift(np.fft.fft(x))
        freq = np.fft.fftshift(np.fft.fftfreq(len(x)))
        axes[row, 2].plot(freq, 20 * np.log10(np.abs(fft) + 1e-8), lw=0.8)
        axes[row, 2].set(title="FFT magnitude", xlabel="cycles / sample", ylabel="dB")
    fig.suptitle("Synthetic RF samples (examples from independent captures)")
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures-per-class", type=int, default=60)
    parser.add_argument("--windows-per-capture", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.captures_per_class < 10 or args.windows_per_capture < 2:
        parser.error("Use at least 10 captures per class and 2 windows per capture")

    # The command line only writes image files, so it never needs a display.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    windows, labels, groups, snrs, manifest = make_dataset(
        rng, args.captures_per_class, args.windows_per_capture
    )
    plot_examples(windows, labels, args.output_dir / "example_signals.png")

    # Split *recordings*, never individual windows from a recording.
    train_idx, test_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=args.seed).split(
            windows, labels, groups
        )
    )
    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    assert train_groups.isdisjoint(test_groups)

    features = np.vstack([extract_features(w) for w in windows])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(features[train_idx], labels[train_idx])
    predictions = model.predict(features[test_idx])
    report = classification_report(labels[test_idx], predictions, labels=CLASSES, zero_division=0)
    matrix = confusion_matrix(labels[test_idx], predictions, labels=CLASSES)
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(cmap="Blues", values_format="d")
    plt.title("Test captures only")
    plt.tight_layout()
    plt.savefig(args.output_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    test_snrs = snrs[test_idx]
    snr_lines = []
    for lower, upper in ((-2, 2), (2, 6), (6, 10), (10, 14)):
        mask = (test_snrs >= lower) & (test_snrs < upper)
        if mask.any():
            accuracy = np.mean(labels[test_idx][mask] == predictions[mask])
            snr_lines.append(f"{lower:>3} to {upper:>2} dB: {accuracy:.3f} ({mask.sum()} samples)")

    for item in manifest:
        item["split"] = "train" if item["capture_id"] in train_groups else "test"
    with (args.output_dir / "capture_manifest.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)

    metrics = (
        f"Synthetic-only baseline; seed={args.seed}\n"
        f"Captures: train={len(train_groups)}, test={len(test_groups)}; "
        f"windows per capture={args.windows_per_capture}\n"
        f"SNR: {SNR_DB_RANGE} dB; carrier offsets: {FREQ_OFFSET_RANGE} cycles/sample\n\n"
        + report
        + "\nAccuracy on signal-only test windows by SNR:\n"
        + "\n".join(snr_lines)
        + "\n\nNoise false-alarm rate: "
        + f"{np.mean(predictions[labels[test_idx] == 'noise'] != 'noise'):.3f}\n"
    )
    (args.output_dir / "metrics.txt").write_text(metrics)
    print(metrics)
    print(f"Results saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
