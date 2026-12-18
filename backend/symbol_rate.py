"""Estimate a recording's symbol rate, so it can be resampled to the model's
timing without the user knowing the rate.

A digital signal's power repeats at its symbol rate once the signal is
band-limited: between two different symbols the filtered waveform dips, and it
does so once per symbol. The squared magnitude of the samples therefore has a
spectral line at the symbol rate, which noise, a tone, and analog signals do
not have. estimate_symbol_rate looks for that line.

Three versions of the recording are squared, because no single one shows the
line for every pulse shape: the samples as they are (enough for pulses the
transmitter already shaped), and the samples through two low-pass filters
around the signal's band (which give rectangular pulses their dips, and
remove noise outside the band). The line is read where it stands highest above
the spectrum around it.

Sharp dips also put lines at two, three, and four times the symbol rate, and
one of those can be the tallest. So the answer is the lowest frequency that
has a clear line of its own and whose multiple is the tallest line.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve, firwin, welch

from prepare import PrepareSettings, resample_ratio
from signal_config import SAMPLES_PER_SYMBOL

# The search covers this many samples per symbol; below 2 a signal cannot be
# sampled without aliasing, and above the upper end a 1,024-sample window
# would hold too few symbols to classify anyway.
MIN_SAMPLES_PER_SYMBOL = 2.05
MAX_SAMPLES_PER_SYMBOL = 32.0
# A line counts when it stands this many times above the median of the
# spectrum around it. The tallest of 100,000 bins of noise reaches about 5.
MIN_STRENGTH = 8.0
# The tallest line may be this multiple of the symbol rate, at most. (A
# recording that was resampled to a higher rate before it was saved also has a
# line at its old sample rate, a whole number of symbol rates up.)
MAX_HARMONIC = 16
# At most this many samples are read, from the start of the recording.
MAX_SAMPLES = 1 << 17
# The two low-pass filters keep these multiples of the signal's half-power
# half-width, which is a little under half the symbol rate for rectangular and
# root-raised-cosine pulses alike: about one and one and a half symbol rates.
FILTER_WIDTHS = (2.0, 3.0)
FILTER_TAPS = 101
# The spectrum's level around a bin is the median of a block this wide, as a
# share of the transform's length.
FLOOR_BLOCK = 1 / 512


@dataclass(frozen=True)
class SymbolRateEstimate:
    """A measured symbol rate."""

    rate: float  # symbols per sample (multiply by the sample rate for symbols per second)
    strength: float  # the line's height over the median of the spectrum around it

    @property
    def samples_per_symbol(self) -> float:
        return 1 / self.rate


def occupied_band(samples: np.ndarray) -> tuple[float, float] | None:
    """The signal's center and its half-power half-width, in cycles per
    sample: the middle and half the extent of the frequencies whose power,
    above the noise floor, is at least half of the peak's. The floor is the
    median power of the frequencies that hold anything at all, so a band that
    resampling left part empty does not pull it to zero. None if nothing
    rises above the floor."""
    frequencies, power = welch(samples, nperseg=min(256, len(samples)), return_onesided=False)
    floor = np.median(power[power > 0.05 * power.max()])
    above = np.maximum(power - floor, 0)
    if above.max() <= 0:
        return None
    strong = above >= 0.5 * above.max()
    # A mean on the circle, so a signal at the band's edge is not split in two.
    center = float(np.angle(np.sum(above[strong] * np.exp(2j * np.pi * frequencies[strong]))) / (2 * np.pi))
    return center, float(np.count_nonzero(strong) / (2 * len(power)))


def _line_spectrum(samples: np.ndarray, size: int) -> np.ndarray:
    """Spectrum of the squared magnitude, each bin divided by the level
    around it: a line's height over its surroundings. The level is the median
    of the bin's block of bins or of a neighboring block, whichever is
    highest, so the edge of a plateau (which band-limited noise has, where its
    band ends) does not pass for a line standing clear on both sides."""
    power = np.abs(samples) ** 2
    spectrum = np.abs(np.fft.rfft((power - power.mean()) * np.hanning(len(power)), size))
    block = max(int(FLOOR_BLOCK * size), 32)
    count = len(spectrum) // block
    medians = np.median(spectrum[: count * block].reshape(count, block), axis=1)
    padded = np.concatenate([medians[:1], medians, medians[-1:]])
    highest = np.maximum(np.maximum(padded[:-2], padded[1:-1]), padded[2:])
    floor = np.repeat(highest, block)
    floor = np.concatenate([floor, np.full(len(spectrum) - len(floor), floor[-1])])
    return spectrum / np.maximum(floor, np.finfo(float).tiny)


def _versions(samples: np.ndarray) -> list[np.ndarray]:
    """The samples as they are, and through each low-pass filter around the
    occupied band (left out when there is no band or the filter would keep
    nearly every frequency)."""
    versions = [samples]
    band = occupied_band(samples)
    if band is None:
        return versions
    center, half_width = band
    centered = samples * np.exp(-2j * np.pi * center * np.arange(len(samples)))
    for width in FILTER_WIDTHS:
        cutoff = width * half_width
        if 0.02 <= cutoff < 0.45 and len(samples) > 3 * FILTER_TAPS:
            versions.append(fftconvolve(centered, firwin(FILTER_TAPS, cutoff, fs=1.0), mode="same"))
    return versions


def estimate_symbol_rate(samples: np.ndarray) -> SymbolRateEstimate | None:
    """The symbol rate of the signal in `samples`, in symbols per sample, or
    None when the squared magnitude has no clear line: noise, a tone, an
    analog signal, or a recording too short to tell."""
    samples = np.asarray(samples, dtype=np.complex128).ravel()[:MAX_SAMPLES]
    if len(samples) < 1024:
        return None
    scale = np.sqrt(np.mean(np.abs(samples) ** 2))
    if not np.isfinite(scale) or scale == 0:
        return None
    samples = samples / scale
    size = 1 << (int(np.ceil(np.log2(len(samples)))) + 1)
    # A little past the slowest rate, so a line right at it is not cut in half.
    lowest, highest = int(size / (1.05 * MAX_SAMPLES_PER_SYMBOL)), int(size / MIN_SAMPLES_PER_SYMBOL)
    spectra = [_line_spectrum(version, size) for version in _versions(samples)]

    def line_at(bin_: float) -> tuple[float, int, np.ndarray]:
        """The tallest line within 3 bins of bin_, over every version."""
        low = max(int(round(bin_)) - 3, 1)
        best = max(spectra, key=lambda spectrum: spectrum[low : low + 7].max())
        peak = low + int(np.argmax(best[low : low + 7]))
        return float(best[peak]), peak, best

    tallest = max(spectra, key=lambda spectrum: spectrum[lowest:highest].max())
    top = lowest + int(np.argmax(tallest[lowest:highest]))
    if tallest[top] < MIN_STRENGTH:
        return None
    strength, peak, spectrum = float(tallest[top]), top, tallest
    for harmonic in range(MAX_HARMONIC, 1, -1):
        if top / harmonic < lowest:
            continue
        found = line_at(top / harmonic)
        if found[0] >= MIN_STRENGTH:
            strength, peak, spectrum = found
            break
    # A parabola through the peak and its neighbors places the line between bins.
    before, at, after = spectrum[peak - 1], spectrum[peak], spectrum[peak + 1]
    curve = before - 2 * at + after
    shift = 0.5 * (before - after) / curve if curve else 0.0
    return SymbolRateEstimate((peak + float(np.clip(shift, -0.5, 0.5))) / size, strength)


# A recording within this share of the model's samples per symbol needs no
# resampling: over one 1,024-sample window its symbols then drift by about a
# quarter of a symbol at most.
TIMING_TOLERANCE = 0.002


@dataclass(frozen=True)
class Timing:
    """What was measured about a recording's symbol timing, and the
    preparation that would match it to the model's."""

    estimate: SymbolRateEstimate | None
    symbol_rate: float | None  # symbols per second; None without a sample rate or an estimate
    matches: bool  # already at the model's samples per symbol
    suggested: PrepareSettings | None  # None when nothing was found or nothing is needed
    summary: str


def _rounded(value: float, digits: int = 4) -> float:
    """value to `digits` significant digits."""
    return float(f"{value:.{digits}g}")


def measure_timing(samples: np.ndarray, sample_rate: float | None) -> Timing:
    """Estimate the recording's symbol rate and say, in plain words, what it
    means for the model, which reads a symbol every SAMPLES_PER_SYMBOL samples."""
    estimate = estimate_symbol_rate(samples)
    if estimate is None:
        return Timing(
            None, None, False, None,
            "No symbol rate was found: the recording's power does not repeat at any one rate "
            f"between {MIN_SAMPLES_PER_SYMBOL:g} and {MAX_SAMPLES_PER_SYMBOL:g} samples per symbol. "
            "Noise, a tone, and analog signals look like this, and so does a signal too short "
            "or too weak to tell.",
        )
    per_symbol = estimate.samples_per_symbol
    known = sample_rate is not None
    symbol_rate = _rounded(estimate.rate * sample_rate) if known else None
    if known:
        measured = (
            f"The recording's power repeats about {symbol_rate:,g} times per second, the mark of "
            f"a symbol rate: {per_symbol:.2f} samples per symbol"
        )
    else:
        measured = (
            f"The recording's power repeats about every {per_symbol:.2f} samples, the mark of a "
            "symbol rate"
        )
    if abs(per_symbol - SAMPLES_PER_SYMBOL) <= TIMING_TOLERANCE * SAMPLES_PER_SYMBOL:
        return Timing(
            estimate, symbol_rate, True, None,
            f"{measured}, which is the model's timing. No resampling is needed.",
        )
    if known:
        suggested = PrepareSettings(symbol_rate=symbol_rate)
        action = f"Preparing it with a symbol rate of {symbol_rate:,g} resamples it to match."
    else:
        # The ratio of small whole numbers that the resampler would use.
        up, down = resample_ratio(SAMPLES_PER_SYMBOL / per_symbol)
        factor = _rounded(up / down)
        suggested = PrepareSettings(factor=factor)
        action = f"Preparing it with a resampling factor of {factor:g} matches it."
    return Timing(
        estimate, symbol_rate, False, suggested,
        f"{measured}, where the model reads a symbol every {SAMPLES_PER_SYMBOL}. {action}",
    )
