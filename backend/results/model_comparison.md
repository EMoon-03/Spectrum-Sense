# Extended model: which classifier?

Seven classes (noise, BPSK, QPSK, 8PSK, 16-QAM, AM, FM), 15 features, 120 synthetic captures per class of 4 windows each; a quarter of the captures held out (split by capture). Probes are never trained on. Seeds: 1, 2, 3, 4, 5. Mean ± standard deviation across seeds.

| Classifier | Top-class accuracy | Answered "uncertain" | Accuracy when answered | 2-FSK flagged at 10 dB | OFDM flagged at 10 dB | Tone flagged at 10 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic | 99.2% ± 0.5% | 3.4% ± 0.7% | 99.7% ± 0.4% | 100.0% ± 0.0% | 99.8% ± 0.4% | 0.0% ± 0.0% |
| boosted trees | 98.8% ± 0.5% | 2.3% ± 0.4% | 99.1% ± 0.6% | 100.0% ± 0.0% | 99.8% ± 0.4% | 0.0% ± 0.0% |
| random forest | 98.9% ± 0.4% | 3.8% ± 0.8% | 99.7% ± 0.2% | 100.0% ± 0.0% | 99.8% ± 0.4% | 0.0% ± 0.0% |

## By true class (top-class accuracy, seed 1)

| Class | logistic | boosted trees | random forest |
| --- | ---: | ---: | ---: |
| noise | 100.0% | 100.0% | 100.0% |
| BPSK | 100.0% | 100.0% | 100.0% |
| QPSK | 100.0% | 100.0% | 100.0% |
| 8PSK | 99.0% | 99.0% | 96.0% |
| 16-QAM | 100.0% | 100.0% | 100.0% |
| AM | 100.0% | 100.0% | 100.0% |
| FM | 100.0% | 99.2% | 100.0% |

## By SNR (signal windows, top-class accuracy, seed 1)

| SNR | logistic | boosted trees | random forest |
| --- | ---: | ---: | ---: |
| -2 to 2 dB | 99.4% | 99.4% | 97.8% |
| 2 to 6 dB | 100.0% | 100.0% | 100.0% |
| 6 to 10 dB | 100.0% | 100.0% | 100.0% |
| 10 to 14 dB | 100.0% | 99.5% | 100.0% |

## Confusion matrix, logistic regression (seed 1)

Rows are the true class, columns the top-scoring class.

| | noise | BPSK | QPSK | 8PSK | 16-QAM | AM | FM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **noise** | 144 | 0 | 0 | 0 | 0 | 0 | 0 |
| **BPSK** | 0 | 96 | 0 | 0 | 0 | 0 | 0 |
| **QPSK** | 0 | 0 | 120 | 0 | 0 | 0 | 0 |
| **8PSK** | 0 | 0 | 0 | 99 | 1 | 0 | 0 |
| **16-QAM** | 0 | 0 | 0 | 0 | 140 | 0 | 0 |
| **AM** | 0 | 0 | 0 | 0 | 0 | 112 | 0 |
| **FM** | 0 | 0 | 0 | 0 | 0 | 0 | 128 |

Generated 2026-12-17 with Python 3.13.18, NumPy 2.5.5, scikit-learn 1.10.0.
