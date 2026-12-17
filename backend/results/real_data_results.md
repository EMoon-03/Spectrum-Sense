# SpectrumSense on real recordings

Measured on 2026-12-17 with `python tools/evaluate_real.py` (Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0). The model is the app's demo model, trained only on simulated signals. On held-out simulated windows it answers "uncertain" for 4% of them and is right about 100% of the rest.

| Recording | Condition | Windows | Right answer | Count | noise | BPSK | QPSK | uncertain | Correct when not uncertain | Uncertain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Intelsat 37e excerpt (bundled) | as recorded (4 samples per symbol) | all windows | none | 30 | 0 | 0 | 0 | 30 | n/a | 30 of 30 (100%) |
| Intelsat 37e excerpt (bundled) | as recorded (4 samples per symbol) | inside a packet | QPSK | 10 | 0 | 0 | 0 | 10 | 0 of 0 | 10 of 10 (100%) |
| Intelsat 37e excerpt (bundled) | as recorded (4 samples per symbol) | in a gap | noise | 0 | 0 | 0 | 0 | 0 | 0 of 0 | 0 of 0 |
| Intelsat 37e excerpt (bundled) | as recorded (4 samples per symbol) | mixed | none | 20 | 0 | 0 | 0 | 20 | n/a | 20 of 20 (100%) |
| Intelsat 37e excerpt (bundled) | resampled by 2/1 to 8 samples per symbol | all windows | none | 60 | 4 | 0 | 32 | 24 | n/a | 24 of 60 (40%) |
| Intelsat 37e excerpt (bundled) | resampled by 2/1 to 8 samples per symbol | inside a packet | QPSK | 28 | 0 | 0 | 28 | 0 | 28 of 28 (100%) | 0 of 28 (0%) |
| Intelsat 37e excerpt (bundled) | resampled by 2/1 to 8 samples per symbol | in a gap | noise | 1 | 1 | 0 | 0 | 0 | 1 of 1 (100%) | 0 of 1 (0%) |
| Intelsat 37e excerpt (bundled) | resampled by 2/1 to 8 samples per symbol | mixed | none | 31 | 3 | 0 | 4 | 24 | n/a | 24 of 31 (77%) |

How to read it:

- **Windows:** every complete 1,024-sample window, as the app classifies an upload. *Correct when not uncertain* counts the answers that name a class and are right; it is n/a where the windows have no single right answer.
- **Intelsat 37e, a heuristic ground truth.** Power averaged over 64 samples is compared with the midpoint of its quiet (10th percentile) and loud (90th percentile) levels, as tools/make_real_example.py does to mark the packets. A window is *inside a packet* (right answer QPSK) when it lies within a loud stretch of at least 500 samples, at least 32 samples from its end and 288 from its start: each packet opens with a 64-symbol BPSK syncword (256 samples as recorded), which this leaves out. It is *in a gap* (right answer noise) when it stays at least 32 samples from every loud stretch, and *mixed* otherwise. These are estimates from power, not the author's labels. Windows of the resampled recording are placed on the samples as recorded.

Sources, used under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/):

- "Test of gr4-packet-modem through an Intelsat 37e C-band transponder" by Daniel Estévez, Zenodo, https://doi.org/10.5281/zenodo.13371136. The bundled excerpt keeps samples 204,000 to 234,719 unchanged.
- "MIGOU-MOD: A dataset of modulated radio signals acquired with MIGOU, a low-power IoT experimental platform" by Ramiro Utrilla, Mendeley Data, https://doi.org/10.17632/fkwr8mzndr.1.
