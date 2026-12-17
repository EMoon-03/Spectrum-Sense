"""Which parts of the demo model's training matter, measured one at a time.

Four models are trained on simulated signals and asked the same three
questions:

  1. Textbook channel only (rectangular pulses, white noise across the band, a
     steady carrier), the eight original features.
  2. Random channels (spectrum_sense.draw_channel), the same eight features,
     one fit per class in the distance check.
  3. Random channels, all eleven features, one fit per class: the app's model.
  4. Random channels, all eleven features, one fit per class and training
     condition (pulse shape, full or part-filled band): a more elaborate
     distance check that was tried and did not do better.

The questions: how are held-out simulated captures answered (each through its
own random channel), how often are signal types the model never trained on
flagged "uncertain" (through random channels too), and how many windows inside
the QPSK packets of the bundled real recording are named QPSK once it is
resampled to 8 samples per symbol. The results go to training_comparison.md in
--output-dir.

  python tools/compare_training.py
  python tools/compare_training.py --seeds 1 2 --output-dir my_results
"""

from __future__ import annotations

import argparse
import datetime
from dataclasses import dataclass
from pathlib import Path
import platform
import sys

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS.parent) not in sys.path:
    sys.path.insert(0, str(TOOLS.parent))

import sklearn  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

import evaluate_real  # noqa: E402
import make_real_example  # noqa: E402
import real_example  # noqa: E402
from iq_formats import load_recording  # noqa: E402
from prepare import PrepareSettings, prepare_recording  # noqa: E402
from signal_config import FEATURE_NAMES, PROBE_KINDS, SAMPLES_PER_WINDOW, UNCERTAIN  # noqa: E402
from spectrum_sense import (  # noqa: E402
    TEXTBOOK,
    classify_features,
    draw_channel,
    extract_features,
    generate_probe_capture,
    make_dataset,
    train_classifier,
    uncertain_rates,
    window_conditions,
)

ORIGINAL_FEATURES = 8  # the columns before the symbol-instant features
PROBE_SNR_DB = 10.0
INTELSAT_SYMBOL_RATE = 125.0


@dataclass(frozen=True)
class Variant:
    name: str
    random_channels: bool
    features: int  # how many of extract_features's columns it uses
    per_condition: bool


VARIANTS = (
    Variant("Textbook channel only, 8 features", False, ORIGINAL_FEATURES, False),
    Variant("Random channels, 8 features, one fit per class", True, ORIGINAL_FEATURES, False),
    Variant("Random channels, 11 features, one fit per class (the app's model)",
            True, len(FEATURE_NAMES), False),
    Variant("Random channels, 11 features, one fit per training condition",
            True, len(FEATURE_NAMES), True),
)


@dataclass(frozen=True)
class Measured:
    uncertain: float  # held-out simulated windows answered "uncertain"
    accuracy: float  # accuracy on the others
    flagged: dict[str, float]  # probe type -> share answered "uncertain"
    real_named: int  # windows inside a real QPSK packet named QPSK
    real_wrong: int  # ... given another class's name
    real_windows: int


def real_packet_rows() -> np.ndarray:
    """Features of the bundled recording's windows that lie inside the QPSK
    part of a packet, after resampling to the model's 8 samples per symbol."""
    recording = load_recording(real_example.EXAMPLE_PATH.name, real_example.EXAMPLE_PATH.read_bytes())
    prepared = prepare_recording(
        recording, PrepareSettings(symbol_rate=INTELSAT_SYMBOL_RATE), limit_samples=False
    )
    samples, (up, down) = prepared.recording.samples, prepared.ratio
    starts = np.arange(len(samples) // SAMPLES_PER_WINDOW) * SAMPLES_PER_WINDOW
    parts = evaluate_real.window_parts(
        make_real_example.loud_stretches(recording.samples),
        [(start * down / up, (start + SAMPLES_PER_WINDOW) * down / up) for start in starts],
    )
    return np.vstack(
        [
            extract_features(samples[start : start + SAMPLES_PER_WINDOW])
            for start, part in zip(starts, parts)
            if part == evaluate_real.PACKET
        ]
    )


def _features(windows: np.ndarray) -> np.ndarray:
    return np.vstack([extract_features(window) for window in windows])


def measure(seed: int, captures_per_class: int, probe_captures: int, real_rows: np.ndarray,
            windows: int = 4) -> list[Measured]:
    """Every variant for one seed. All variants answer the same held-out
    captures and the same probes, each through its own random channel."""
    rng = np.random.default_rng(seed)
    captures, labels, groups, _, manifest = make_dataset(rng, captures_per_class, windows)
    rows, conditions = _features(captures), window_conditions(manifest, groups)
    train, test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(rows, labels, groups)
    )
    # The textbook-only model trains on as many captures, from the same seed.
    plain_captures, plain_labels, plain_groups, _, _ = make_dataset(
        np.random.default_rng(seed), captures_per_class, windows, channel=TEXTBOOK
    )
    plain_rows = _features(plain_captures)
    plain_train, _ = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(
            plain_rows, plain_labels, plain_groups
        )
    )
    probe_rng = np.random.default_rng(seed + 1)
    probes = {
        kind: _features(
            np.vstack(
                [
                    generate_probe_capture(
                        kind, probe_rng, windows, snr_db=PROBE_SNR_DB, channel=draw_channel(probe_rng)
                    )
                    for _ in range(probe_captures)
                ]
            )
        )
        for kind in PROBE_KINDS
    }
    measured = []
    for variant in VARIANTS:
        keep = slice(0, variant.features)
        if variant.random_channels:
            model, _, _ = train_classifier(
                rows[train][:, keep], labels[train], groups[train], seed=seed,
                conditions=conditions[train] if variant.per_condition else None,
            )
        else:
            model, _, _ = train_classifier(
                plain_rows[plain_train][:, keep], plain_labels[plain_train], plain_groups[plain_train],
                seed=seed,
            )
        _, decisions = classify_features(model, rows[test][:, keep])
        rejected, accuracy = uncertain_rates(decisions, labels[test])
        flagged = {
            kind: float(np.mean([item.label == UNCERTAIN
                                 for item in classify_features(model, probe[:, keep])[1]]))
            for kind, probe in probes.items()
        }
        real = [item.label for item in classify_features(model, real_rows[:, keep])[1]]
        measured.append(
            Measured(
                rejected, accuracy, flagged, real.count("QPSK"),
                sum(label not in ("QPSK", UNCERTAIN) for label in real), len(real),
            )
        )
    return measured


def _pct(values) -> str:
    values = [value for value in values if not np.isnan(value)]
    return "n/a" if not values else f"{np.mean(values):.1%}"


def report(seeds: list[int], captures_per_class: int = 200, probe_captures: int = 25) -> str:
    real_rows = real_packet_rows()
    by_seed = [measure(seed, captures_per_class, probe_captures, real_rows) for seed in seeds]
    lines = [
        "# Demo model: which parts of the training matter?",
        "",
        f"Three classes (noise, BPSK, QPSK), {captures_per_class} synthetic captures per class of 4 "
        "windows each; a quarter of the captures held out (split by capture). The held-out "
        f"captures and the probes ({', '.join(PROBE_KINDS)}, never trained on, at "
        f"{PROBE_SNR_DB:g} dB) each pass through their own random channel. The real windows are "
        f"the {len(real_rows)} of the bundled Intelsat 37e excerpt that lie inside the QPSK part "
        "of a packet, resampled to 8 samples per symbol; no model trains on them. "
        f"Seeds: {', '.join(map(str, seeds))}; shares are means across seeds, and the real "
        "counts are given per seed.",
        "",
        '| Training | Held-out: answered "uncertain" | Held-out: accuracy when answered | '
        + " | ".join(f"{kind} flagged" for kind in PROBE_KINDS)
        + " | Real QPSK windows named QPSK | Real windows misnamed |",
        "| --- | ---: | ---: | " + " | ".join("---:" for _ in PROBE_KINDS) + " | ---: | ---: |",
    ]
    for index, variant in enumerate(VARIANTS):
        results = [measured[index] for measured in by_seed]
        lines.append(
            f"| {variant.name} | {_pct([r.uncertain for r in results])} | "
            f"{_pct([r.accuracy for r in results])} | "
            + " | ".join(_pct([r.flagged[kind] for r in results]) for kind in PROBE_KINDS)
            + f" | {', '.join(str(r.real_named) for r in results)} of {results[0].real_windows} | "
            f"{', '.join(str(r.real_wrong) for r in results)} |"
        )
    lines += [
        "",
        "How to read it: the first row is the model before it trained on random channels. It "
        "flags the probes, but it also declines most held-out captures and every real window, "
        "because shaped pulses, part-filled bands, and a wandering carrier are all unlike its "
        "training data. The second row shows why training on random channels is not enough by "
        "itself: the real windows are named, and so is almost everything else, because one fit "
        "around every channel of a class is loose enough to take in 8PSK and 16-QAM. The "
        "three symbol-instant features (third row, the app's model) win back the probes "
        "without losing the real windows. Fitting each class once per training condition "
        "(fourth row) was the other idea for tightening the check; with the new features it "
        "does no better, so the app keeps one fit per class.",
        "",
        f"Generated {datetime.date.today().isoformat()} with Python {platform.python_version()}, "
        f"NumPy {np.__version__}, scikit-learn {sklearn.__version__}.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare four ways of training the demo model.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    parser.add_argument("--captures-per-class", type=int, default=200)
    parser.add_argument("--probe-captures", type=int, default=25)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    text = report(args.seeds, args.captures_per_class, args.probe_captures)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "training_comparison.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
