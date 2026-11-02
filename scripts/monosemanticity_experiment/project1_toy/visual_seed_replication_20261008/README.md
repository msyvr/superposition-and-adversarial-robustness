# Fixed training-seed replication

Question: does the existing five-concept, two-dimensional detection boundary survive training initialisation and minibatch-order variability? Same registered images, targets, midpoint detectors, noise draws and success criterion. Exactly three additional seeds, fixed before running, no replacements. Each run has its own pre-run protocol. Changes: initialisation 20261031/32/33 and minibatch seed initialisation+5. Original initialisation 20261030 used minibatch 20261035.

| Initialisation | Clean risk gap | Calibration prediction | Observed crossing bin | Registered criterion |
|---|---:|---:|---|---|
| 20261030 | -0.20505 | 0.16849808 | 0.150-0.175 | pass |
| 20261031 | -0.20097 | 0.16752781 | 0.150-0.175 | pass |
| 20261032 | -0.20221 | 0.16959066 | 0.150-0.175 | pass |
| 20261033 | -0.20904 | 0.17057272 | 0.150-0.175 | pass |

All runs completed 80 epochs and passed all prerequisites. Predictions were frozen before constructing/scoring test images. Independent verify.py replays stored state/background/noise losses exactly; formula differences at most 2.22e-16. All final iterates retained. The ideal prediction is 0.17108536645544026. Bin midpoints are not exact roots. Bootstrap intervals quantify backgrounds conditional on each model pair, not independent datasets. Seed 20261032 has a bootstrap crossing midpoint interval [0.1625,0.178125]; other seeds [0.1625,0.1625], reflecting grid resolution.

The original runner omitted a promised descriptive training-window field. As with the original experiment, post-run TRAINING_DIAGNOSTIC.json records it without changing frozen predictions or gates. 80 epochs is not a stationarity certificate.

Reproduce: execute each seed folder's run.py using the D: storage launcher, in a fresh output folder, then verify.py. Each run preserves full original code, images, models, raw draws, predictions, hashes and results. summarize.py aggregates those files without altering them. Plot: p=0.2; negative is sharing better; positive is mono better; gray band is the observed bin; dashed black is the existing ideal formula.

Conclusion: this controlled result survives the three additional training seeds tested. Prescribed code geometry and post-encoder Gaussian noise remain essential scope limits. No natural semantic geometry, pixel corruption, diffusion transfer, optimal decoder or main-track acceptance is established.


## Frequency notation clarification (2026-10-09)

Distinguish p_train from p_eval. The learned toy/image experiments in this folder train at p_train=.2; their horizontal frequency heatmaps sweep p_eval while preserving models and detectors. Fixed prescribed toy codes have no representation-training frequency. All five features have the same independent activation probability in each distribution, not heterogeneous p_i. A p_eval=.2 noise slice differs from a training-frequency sweep. Earlier figures remain archived; relabelled plots and the cross-experiment audit are in ../frequency_clarification_20261009/. Curve colors have method-specific meanings: read the caption. No raw values or frozen predictions were changed.
