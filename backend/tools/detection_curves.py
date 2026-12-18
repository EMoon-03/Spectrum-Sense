"""The "uncertain" answer as a detector, and the model's sensitivity to weak signals.

The app flags a window "uncertain" when its distance to the nearest trained
class is above a limit. That limit is one point on a curve: lower it and more
signals of unknown types are flagged, but more known signals are declined too.
This tool measures the whole curve instead of the one point, and measures how
the answer to a known signal changes as it sinks into the noise.

  1. Unknown-signal detection. For each probe type the model never trained on
     (8PSK, 16-QAM, a tone) and each SNR: the area under the curve of "probe
     windows flagged" against "known windows declined" as the distance limit
     moves, the share flagged at fixed shares of known windows declined, and
     the share of known windows that would have to be declined to flag 90% of
     the probe.
  2. Sensitivity. For BPSK and QPSK from far below the training range to its
     top: the share of windows named correctly, answered "uncertain", called
     noise (a miss), or given another class's name.

Every capture, known or probe, passes through its own random channel
(spectrum_sense.draw_channel). Results go to detection_curves.md and
detection_curves.png in --output-dir.

  python tools/detection_curves.py
  python tools/detection_curves.py --seeds 1 2 --output-dir my_results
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

from signal_config import (  # noqa: E402
    DISTANCE_PERCENTILE,
    PROBE_KINDS,
    SNR_DB_RANGE,
    UNCERTAIN,
)
from spectrum_sense import (  # noqa: E402
    classify_features,
    draw_channel,
    extract_features,
    generate_capture,
    generate_probe_capture,
    make_dataset,
    train_classifier,
)

PROBE_SNRS_DB = (0, 2, 4, 6, 8, 10, 12, 14)
SENSITIVITY_SNRS_DB = (-12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 10, 14)
SIGNALS = ("BPSK", "QPSK")
# Shares of known windows declined at which the share of probes flagged is read.
DECLINED_SHARES = (0.01, 0.025, 0.05, 0.10)
TARGET_FLAGGED = 0.90
OUTCOMES = ("named correctly", UNCERTAIN, "called noise", "given another class")


def auroc(known: np.ndarray, probe: np.ndarray) -> float:
    """The chance that a probe window lies farther from the trained classes
    than a known window does (ties count half): 1 separates them perfectly,
    0.5 is no better than a coin."""
    known, probe = np.sort(np.asarray(known, float)), np.asarray(probe, float)
    below = np.searchsorted(known, probe, side="left")
    ties = np.searchsorted(known, probe, side="right") - below
    return float(np.mean((below + 0.5 * ties) / len(known)))


def flagged_at(known: np.ndarray, probe: np.ndarray, declined: float) -> float:
    """Share of probe windows flagged when the distance limit is set so that
    the share `declined` of known windows lies above it."""
    limit = np.quantile(np.asarray(known, float), 1 - declined)
    return float(np.mean(np.asarray(probe, float) > limit))


def declined_for(known: np.ndarray, probe: np.ndarray, flagged: float = TARGET_FLAGGED) -> float:
    """Share of known windows that lie above the distance limit that flags
    the share `flagged` of probe windows."""
    limit = np.quantile(np.asarray(probe, float), 1 - flagged)
    return float(np.mean(np.asarray(known, float) > limit))


def curve(known: np.ndarray, probe: np.ndarray, declined: np.ndarray) -> np.ndarray:
    """flagged_at for each share in `declined`."""
    return np.array([flagged_at(known, probe, share) for share in declined])


@dataclass(frozen=True)
class SeedResult:
    limit: float  # the model's distance limit
    declined: float  # share of held-out known windows above it
    known: np.ndarray  # distances of the held-out known windows
    probes: dict[tuple[str, int], np.ndarray]  # (kind, SNR) -> distances
    flagged: dict[tuple[str, int], float]  # (kind, SNR) -> share answered "uncertain" by the app's rule
    outcomes: dict[tuple[str, int], dict[str, float]]  # (class, SNR) -> share per outcome
    noise_named: float  # share of held-out noise windows named as a signal


def _features(windows: np.ndarray) -> np.ndarray:
    return np.vstack([extract_features(window) for window in windows])


def measure(seed: int, captures_per_class: int = 200, probe_captures: int = 25,
            windows: int = 4, probe_snrs=PROBE_SNRS_DB, sensitivity_snrs=SENSITIVITY_SNRS_DB) -> SeedResult:
    """Train the app's model for one seed (the same captures and split as
    build_demo_model) and measure both curves on windows it never trained on."""
    rng = np.random.default_rng(seed)
    captures, labels, groups, _, _ = make_dataset(rng, captures_per_class, windows)
    rows = _features(captures)
    train, test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(rows, labels, groups)
    )
    model, _, _ = train_classifier(rows[train], labels[train], groups[train], seed=seed)
    _, held_out = classify_features(model, rows[test])
    known = np.array([item.distance for item in held_out])
    noise = [item.label for item, label in zip(held_out, labels[test]) if label == "noise"]

    probe_rng = np.random.default_rng(seed + 1)
    probes, flagged = {}, {}
    for kind in PROBE_KINDS:
        for snr in probe_snrs:
            made = np.vstack(
                [
                    generate_probe_capture(kind, probe_rng, windows, snr_db=snr, channel=draw_channel(probe_rng))
                    for _ in range(probe_captures)
                ]
            )
            _, decisions = classify_features(model, _features(made))
            probes[kind, snr] = np.array([item.distance for item in decisions])
            flagged[kind, snr] = float(np.mean([item.label == UNCERTAIN for item in decisions]))

    signal_rng = np.random.default_rng(seed + 2)
    outcomes = {}
    for label in SIGNALS:
        for snr in sensitivity_snrs:
            made = np.vstack(
                [
                    generate_capture(label, signal_rng, windows, snr_db_override=snr, channel=draw_channel(signal_rng))[0]
                    for _ in range(probe_captures)
                ]
            )
            answers = [item.label for item in classify_features(model, _features(made))[1]]
            counts = {
                "named correctly": answers.count(label),
                UNCERTAIN: answers.count(UNCERTAIN),
                "called noise": answers.count("noise"),
            }
            counts["given another class"] = len(answers) - sum(counts.values())
            outcomes[label, snr] = {name: count / len(answers) for name, count in counts.items()}
    return SeedResult(
        model.distance_threshold,
        float(np.mean(known > model.distance_threshold)),
        known,
        probes,
        flagged,
        outcomes,
        float(np.mean([label not in ("noise", UNCERTAIN) for label in noise])) if noise else float("nan"),
    )


def _mean(values) -> float:
    return float(np.mean(list(values)))


def _pct(value: float) -> str:
    return f"{value:.1%}"


def half_point(snrs, shares) -> float | None:
    """The SNR at which a rising share first crosses one half, by linear
    interpolation between the measured SNRs; None if it never does."""
    for (low, a), (high, b) in zip(zip(snrs, shares), zip(snrs[1:], shares[1:])):
        if a < 0.5 <= b:
            return float(low + (0.5 - a) * (high - low) / (b - a))
    return None


def report(results: list[SeedResult], seeds: list[int], probe_snrs=PROBE_SNRS_DB,
           sensitivity_snrs=SENSITIVITY_SNRS_DB) -> str:
    windows = len(next(iter(results[0].probes.values())))
    lines = [
        '# The "uncertain" answer as a detector',
        "",
        f"The app's model (noise, BPSK, QPSK), trained once per seed ({', '.join(map(str, seeds))}); "
        f"{len(results[0].known)} held-out known windows and {windows} windows per probe type and "
        "SNR for each seed, every capture through its own random channel. Shares are means "
        "across seeds.",
        "",
        "## The operating point",
        "",
        f"The limit is the {DISTANCE_PERCENTILE:g}th percentile of distances in the calibration "
        f"captures, so it should decline about {1 - DISTANCE_PERCENTILE / 100:.1%} of known "
        f"windows. On held-out windows it declines **{_pct(_mean(r.declined for r in results))}** "
        f"(by seed: {', '.join(_pct(r.declined) for r in results)}). The score check declines a few "
        "more; the tables below move the distance limit alone.",
        "",
        "## Unknown-signal detection: area under the curve",
        "",
        "The chance that a probe window lies farther from the trained classes than a known window "
        "does. 100% separates them at some limit; 50% is a coin.",
        "",
        "| Probe | " + " | ".join(f"{snr} dB" for snr in probe_snrs) + " |",
        "| --- | " + " | ".join("---:" for _ in probe_snrs) + " |",
    ]
    for kind in PROBE_KINDS:
        lines.append(
            f"| {kind} | "
            + " | ".join(_pct(_mean(auroc(r.known, r.probes[kind, snr]) for r in results)) for snr in probe_snrs)
            + " |"
        )
    lines += [
        "",
        "## What moving the limit would buy",
        "",
        "Share of probe windows flagged when the limit declines a given share of known windows, "
        f"and the share of known windows that must be declined to flag {TARGET_FLAGGED:.0%} of the probe.",
        "",
        "| Probe | SNR | "
        + " | ".join(f"Flagged at {share:.1%} declined" for share in DECLINED_SHARES)
        + f" | Declined to flag {TARGET_FLAGGED:.0%} |",
        "| --- | ---: | " + " | ".join("---:" for _ in DECLINED_SHARES) + " | ---: |",
    ]
    for kind in PROBE_KINDS:
        for snr in probe_snrs:
            cells = [
                _pct(_mean(flagged_at(r.known, r.probes[kind, snr], share) for r in results))
                for share in DECLINED_SHARES
            ]
            needed = _pct(_mean(declined_for(r.known, r.probes[kind, snr]) for r in results))
            lines.append(f"| {kind} | {snr} dB | " + " | ".join(cells) + f" | {needed} |")
    lines += [
        "",
        "## Flagged by the app's rule",
        "",
        'Share of probe windows answered "uncertain" by the model as it runs (distance limit and score check).',
        "",
        "| Probe | " + " | ".join(f"{snr} dB" for snr in probe_snrs) + " |",
        "| --- | " + " | ".join("---:" for _ in probe_snrs) + " |",
    ]
    for kind in PROBE_KINDS:
        lines.append(
            f"| {kind} | " + " | ".join(_pct(_mean(r.flagged[kind, snr] for r in results)) for snr in probe_snrs) + " |"
        )
    lines += [
        "",
        "## Sensitivity: a known signal sinking into the noise",
        "",
        f"The model trained on SNRs from {SNR_DB_RANGE[0]:g} to {SNR_DB_RANGE[1]:g} dB. Below that a "
        "signal is first declined and then called noise: a miss, not a wrong name.",
        "",
        "| Signal | SNR | " + " | ".join(name.capitalize() for name in OUTCOMES) + " |",
        "| --- | ---: | " + " | ".join("---:" for _ in OUTCOMES) + " |",
    ]
    for label in SIGNALS:
        for snr in sensitivity_snrs:
            lines.append(
                f"| {label} | {snr} dB | "
                + " | ".join(_pct(_mean(r.outcomes[label, snr][name] for r in results)) for name in OUTCOMES)
                + " |"
            )
    lines.append("")
    for label in SIGNALS:
        named = [_mean(r.outcomes[label, snr]["named correctly"] for r in results) for snr in sensitivity_snrs]
        heard = [1 - _mean(r.outcomes[label, snr]["called noise"] for r in results) for snr in sensitivity_snrs]
        named_at, heard_at = half_point(sensitivity_snrs, named), half_point(sensitivity_snrs, heard)
        if named_at is not None and heard_at is not None:
            lines.append(
                f"- {label}: half of the windows are told from noise at about {heard_at:.1f} dB "
                f"and half are named at about {named_at:.1f} dB."
            )
    lines += [
        f"- Noise: {_pct(_mean(r.noise_named for r in results))} of held-out noise windows are "
        "named as a signal (false alarms).",
        "",
        f"Generated {datetime.date.today().isoformat()} with Python {platform.python_version()}, "
        f"NumPy {np.__version__}, scikit-learn {sklearn.__version__}.",
        "",
    ]
    return "\n".join(lines)


# Colors: the first three categorical slots and one sequential ramp, light to
# dark, on a white surface. Text stays in the text inks.
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894")
RAMP = ("#84b9f3", "#338ced", "#2370cd", "#0f4a96")
ROC_SNRS_DB = (4, 6, 8, 10)


def figure(results: list[SeedResult], path: Path, probe_snrs=PROBE_SNRS_DB,
           sensitivity_snrs=SENSITIVITY_SNRS_DB) -> None:
    """Three panels: 16-QAM's curve at four SNRs with the operating point,
    each probe's flag rate by SNR, and what happens to QPSK below the range."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=140)
    for ax in axes:
        ax.set_facecolor("white")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylim(0, 1.04)

    # 1. Moving the limit: 16-QAM at four SNRs.
    ax = axes[0]
    declined = np.linspace(0.002, 0.20, 100)
    # The share of known windows the limit is set to decline. What each
    # seed's limit declines on held-out windows varies around it (the report).
    point = 1 - DISTANCE_PERCENTILE / 100
    snrs = [snr for snr in ROC_SNRS_DB if snr in probe_snrs]
    for snr, color in zip(snrs, RAMP[-len(snrs):]):
        flagged = np.mean([curve(r.known, r.probes["16-QAM", snr], declined) for r in results], axis=0)
        ax.plot(declined, flagged, color=color, linewidth=2, solid_capstyle="round", label=f"{snr} dB")
        at_point = _mean(flagged_at(r.known, r.probes["16-QAM", snr], point) for r in results)
        ax.plot([point], [at_point], "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
    ax.axvline(point, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(f"the app's limit is\nset to decline {point:.1%}", (point, 0.03), xytext=(8, 0),
                textcoords="offset points", color=MUTED, fontsize=10, va="bottom")
    ax.set_xlim(0, 0.205)
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], title="SNR", frameon=False, loc="lower right",
              labelcolor=INK, handlelength=1.6, alignment="left")
    ax.set_xlabel("Known windows declined", color=MUTED)
    ax.set_title("Moving the limit: 16-QAM flagged", loc="left", color=INK, fontsize=12.5, pad=12)

    # 2. Each probe type at the app's limit, by SNR.
    ax = axes[1]
    for kind, color in zip(PROBE_KINDS, SERIES):
        rates = [_mean(r.flagged[kind, snr] for r in results) for snr in probe_snrs]
        ax.plot(probe_snrs, rates, color=color, linewidth=2, marker="o", markersize=6.5,
                markeredgecolor="white", markeredgewidth=1.5, label=kind, solid_capstyle="round")
    ax.set_xticks(list(probe_snrs))
    ax.set_xlabel("SNR (dB)", color=MUTED)
    ax.set_title("Never trained on: flagged by the app's rule", loc="left", color=INK, fontsize=12.5, pad=12)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK, handlelength=1.6)

    # 3. A known signal sinking into the noise.
    ax = axes[2]
    names = ("named correctly", UNCERTAIN, "called noise")
    labels = ("named QPSK", 'answered "uncertain"', "called noise (missed)")
    for name, label, color in zip(names, labels, SERIES):
        shares = [_mean(r.outcomes["QPSK", snr][name] for r in results) for snr in sensitivity_snrs]
        ax.plot(sensitivity_snrs, shares, color=color, linewidth=2, marker="o", markersize=6.5,
                markeredgecolor="white", markeredgewidth=1.5, label=label, solid_capstyle="round")
    ax.axvspan(SNR_DB_RANGE[0], SNR_DB_RANGE[1], color="#f3f3f3", zorder=0)
    ax.annotate("training range", (SNR_DB_RANGE[1], 0.07), xytext=(-4, 0), textcoords="offset points",
                color=MUTED, fontsize=10, va="bottom", ha="right")
    ax.set_xticks([snr for snr in sensitivity_snrs if snr % 4 == 0 or snr in (-2, 2, 6, 10, 14)])
    ax.set_xlabel("SNR (dB)", color=MUTED)
    ax.set_title("QPSK sinking into the noise", loc="left", color=INK, fontsize=12.5, pad=12)
    ax.legend(frameon=False, loc="center right", labelcolor=INK, handlelength=1.6)

    fig.tight_layout(w_pad=3)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Measure the "uncertain" answer as a detector.')
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4])
    parser.add_argument("--captures-per-class", type=int, default=200)
    parser.add_argument("--probe-captures", type=int, default=25)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    results = [measure(seed, args.captures_per_class, args.probe_captures) for seed in args.seeds]
    text = report(results, args.seeds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "detection_curves.md").write_text(text, encoding="utf-8")
    figure(results, args.output_dir / "detection_curves.png")
    print(text)
    print(f"Wrote {args.output_dir / 'detection_curves.md'} and {args.output_dir / 'detection_curves.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
