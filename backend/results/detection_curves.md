# The "uncertain" answer as a detector

The app's model (noise, BPSK, QPSK), trained once per seed (42, 1, 2, 3, 4); 600 held-out known windows and 100 windows per probe type and SNR for each seed, every capture through its own random channel. Shares are means across seeds.

## The operating point

The limit is the 97.5th percentile of distances in the calibration captures, so it should decline about 2.5% of known windows. On held-out windows it declines **2.3%** (by seed: 3.5%, 0.7%, 1.7%, 4.2%, 1.5%). The score check declines a few more; the tables below move the distance limit alone.

## Unknown-signal detection: area under the curve

The chance that a probe window lies farther from the trained classes than a known window does. 100% separates them at some limit; 50% is a coin.

| Probe | 0 dB | 2 dB | 4 dB | 6 dB | 8 dB | 10 dB | 12 dB | 14 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8PSK | 85.2% | 95.0% | 99.3% | 99.8% | 99.9% | 100.0% | 100.0% | 100.0% |
| 16-QAM | 83.7% | 84.1% | 88.3% | 95.0% | 97.3% | 98.5% | 99.1% | 99.3% |
| tone | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## What moving the limit would buy

Share of probe windows flagged when the limit declines a given share of known windows, and the share of known windows that must be declined to flag 90% of the probe.

| Probe | SNR | Flagged at 1.0% declined | Flagged at 2.5% declined | Flagged at 5.0% declined | Flagged at 10.0% declined | Declined to flag 90% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8PSK | 0 dB | 5.8% | 16.4% | 30.8% | 55.0% | 34.6% |
| 8PSK | 2 dB | 40.2% | 62.8% | 72.4% | 85.2% | 13.8% |
| 8PSK | 4 dB | 84.2% | 95.2% | 98.6% | 99.6% | 1.2% |
| 8PSK | 6 dB | 99.2% | 100.0% | 100.0% | 100.0% | 0.3% |
| 8PSK | 8 dB | 100.0% | 100.0% | 100.0% | 100.0% | 0.1% |
| 8PSK | 10 dB | 100.0% | 100.0% | 100.0% | 100.0% | 0.1% |
| 8PSK | 12 dB | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| 8PSK | 14 dB | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| 16-QAM | 0 dB | 6.4% | 13.6% | 25.6% | 51.2% | 39.8% |
| 16-QAM | 2 dB | 8.2% | 18.0% | 31.8% | 49.6% | 39.8% |
| 16-QAM | 4 dB | 9.0% | 19.6% | 35.4% | 58.4% | 26.1% |
| 16-QAM | 6 dB | 23.2% | 41.6% | 61.8% | 86.4% | 10.7% |
| 16-QAM | 8 dB | 39.0% | 69.0% | 82.6% | 96.4% | 6.2% |
| 16-QAM | 10 dB | 61.6% | 84.0% | 93.6% | 99.4% | 3.4% |
| 16-QAM | 12 dB | 73.6% | 94.8% | 98.8% | 100.0% | 1.8% |
| 16-QAM | 14 dB | 78.8% | 96.6% | 99.4% | 100.0% | 1.4% |
| tone | 0 dB | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| tone | 2 dB | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| tone | 4 dB | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| tone | 6 dB | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| tone | 8 dB | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| tone | 10 dB | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| tone | 12 dB | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| tone | 14 dB | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |

## Flagged by the app's rule

Share of probe windows answered "uncertain" by the model as it runs (distance limit and score check).

| Probe | 0 dB | 2 dB | 4 dB | 6 dB | 8 dB | 10 dB | 12 dB | 14 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8PSK | 15.2% | 55.4% | 92.6% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 16-QAM | 29.4% | 16.6% | 13.2% | 32.4% | 57.4% | 81.4% | 90.4% | 94.4% |
| tone | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## Sensitivity: a known signal sinking into the noise

The model trained on SNRs from -2 to 14 dB. Below that a signal is first declined and then called noise: a miss, not a wrong name.

| Signal | SNR | Named correctly | Uncertain | Called noise | Given another class |
| --- | ---: | ---: | ---: | ---: | ---: |
| BPSK | -12 dB | 0.0% | 2.2% | 97.6% | 0.2% |
| BPSK | -10 dB | 0.0% | 2.4% | 97.6% | 0.0% |
| BPSK | -8 dB | 0.0% | 11.2% | 88.8% | 0.0% |
| BPSK | -6 dB | 0.0% | 71.0% | 29.0% | 0.0% |
| BPSK | -4 dB | 12.6% | 85.8% | 1.6% | 0.0% |
| BPSK | -2 dB | 66.6% | 33.4% | 0.0% | 0.0% |
| BPSK | 0 dB | 89.4% | 10.6% | 0.0% | 0.0% |
| BPSK | 2 dB | 98.2% | 1.8% | 0.0% | 0.0% |
| BPSK | 4 dB | 99.6% | 0.4% | 0.0% | 0.0% |
| BPSK | 6 dB | 99.4% | 0.6% | 0.0% | 0.0% |
| BPSK | 10 dB | 99.2% | 0.8% | 0.0% | 0.0% |
| BPSK | 14 dB | 97.6% | 2.4% | 0.0% | 0.0% |
| QPSK | -12 dB | 0.0% | 1.6% | 98.4% | 0.0% |
| QPSK | -10 dB | 0.0% | 1.0% | 99.0% | 0.0% |
| QPSK | -8 dB | 0.0% | 1.6% | 98.4% | 0.0% |
| QPSK | -6 dB | 1.0% | 6.6% | 92.4% | 0.0% |
| QPSK | -4 dB | 19.6% | 27.4% | 53.0% | 0.0% |
| QPSK | -2 dB | 72.2% | 15.8% | 12.0% | 0.0% |
| QPSK | 0 dB | 95.6% | 4.2% | 0.2% | 0.0% |
| QPSK | 2 dB | 99.0% | 1.0% | 0.0% | 0.0% |
| QPSK | 4 dB | 99.6% | 0.4% | 0.0% | 0.0% |
| QPSK | 6 dB | 99.8% | 0.2% | 0.0% | 0.0% |
| QPSK | 10 dB | 98.2% | 1.8% | 0.0% | 0.0% |
| QPSK | 14 dB | 96.4% | 3.6% | 0.0% | 0.0% |

- BPSK: half of the windows are told from noise at about -6.7 dB and half are named at about -2.6 dB.
- QPSK: half of the windows are told from noise at about -3.9 dB and half are named at about -2.8 dB.
- Noise: 0.0% of held-out noise windows are named as a signal (false alarms).

Generated 2026-12-17 with Python 3.13.18, NumPy 2.5.5, scikit-learn 1.10.0.
