# Demo model: which parts of the training matter?

Three classes (noise, BPSK, QPSK), 200 synthetic captures per class of 4 windows each; a quarter of the captures held out (split by capture). The held-out captures and the probes (8PSK, 16-QAM, tone, never trained on, at 10 dB) each pass through their own random channel. The real windows are the 28 of the bundled Intelsat 37e excerpt that lie inside the QPSK part of a packet, resampled to 8 samples per symbol; no model trains on them. Seeds: 42, 1, 2, 3, 4; shares are means across seeds, and the real counts are given per seed.

| Training | Held-out: answered "uncertain" | Held-out: accuracy when answered | 8PSK flagged | 16-QAM flagged | tone flagged | Real QPSK windows named QPSK | Real windows misnamed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Textbook channel only, 8 features | 57.6% | 99.0% | 100.0% | 100.0% | 100.0% | 0, 0, 0, 0, 0 of 28 | 0, 0, 0, 0, 0 |
| Random channels, 8 features, one fit per class | 3.2% | 99.1% | 30.0% | 9.6% | 100.0% | 28, 28, 28, 28, 28 of 28 | 0, 0, 0, 0, 0 |
| Random channels, 11 features, one fit per class (the app's model) | 2.4% | 99.9% | 100.0% | 79.2% | 100.0% | 28, 28, 28, 28, 28 of 28 | 0, 0, 0, 0, 0 |
| Random channels, 11 features, one fit per training condition | 2.4% | 99.9% | 100.0% | 70.0% | 100.0% | 28, 28, 27, 28, 28 of 28 | 0, 0, 0, 0, 0 |

How to read it: the first row is the model before it trained on random channels. It flags the probes, but it also declines most held-out captures and every real window, because shaped pulses, part-filled bands, and a wandering carrier are all unlike its training data. The second row shows why training on random channels is not enough by itself: the real windows are named, and so is almost everything else, because one fit around every channel of a class is loose enough to take in 8PSK and 16-QAM. The three symbol-instant features (third row, the app's model) win back the probes without losing the real windows. Fitting each class once per training condition (fourth row) was the other idea for tightening the check; with the new features it does no better, so the app keeps one fit per class.

Generated 2026-12-17 with Python 3.13.18, NumPy 2.5.5, scikit-learn 1.10.0.
