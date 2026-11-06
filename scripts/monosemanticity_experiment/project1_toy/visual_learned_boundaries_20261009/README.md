# Visual transfer of three learned n5,m2 boundaries

## Motivation and prediction

The original visual study taught a CNN one prescribed pentagon. This experiment uses all three p=.2 dictionaries from the locally converged recovery experiment, with their learned thresholds and energy allocation. The question is whether the three different mathematically predicted crossing locations survive image-to-code learning. The expected ordering was start1 < start2 < start0. PROTOCOL.md predates training; the ideal roots and code hashes were frozen before training; calibration predictions before test scoring.

## Fixed design

Four CNNs (three shared targets, one common mono target), same initialization 20261092, minibatch seed 20261095, existing architecture, Adam learning rate .005, 80 epochs, batch size 128. All four completed 80 epochs, no restarts. Five synthetic marks on existing CIFAR backgrounds. New 64 training / 32 calibration / 128 test backgrounds exclude the original study's background IDs. All 32 states rendered. Training at p=.2, target dictionary energy 2. Test Gaussian noise is added at the 2D code, not pixels. Heads and thresholds remain frozen. This is a controlled transfer of learned TOY geometries into supervised CNN code targets, not free discovery of visual semantics.

## Results

|Code start|Ideal root (pretraining)|Calibration root|Observed bracket|Ideal-to-midpoint error|Clean risk gap|Registered pass|
|---|---:|---:|---|---:|---:|---|
|0|0.258799912|0.258484539|[0.255,0.260]|0.001300|-0.248680|True|
|1|0.113987228|0.104482118|[0.105,0.110]|0.006487|-0.123613|True|
|2|0.128912365|0.127522940|[0.120,0.125]|0.006412|-0.313240|True|

All three pass the predeclared absolute crossing-error tolerance .025 and retain negative held-out clean risk gaps. The ideal-to-midpoint errors are .00130,.00649,.00641. Importantly, ideal roots for starts 1 and 2 are outside their fine observed brackets (and above their root-midpoint bootstrap intervals), so this is approximate quantitative transfer, not exact fine-grid agreement. Calibration error is reported separately and is not substituted for ideal success.

All 512 paired background bootstrap replicates resolve a root for each code. Conditional 95% midpoint intervals: start0 [.2525,.2625],start1 [.1025,.1125],start2 [.1225,.1275]. The pairwise start2-minus-start1 midpoint interval is [.010,.020]; start0-minus-start2 [.130,.140]; start0-minus-start1 [.145,.155]. Every lower endpoint is positive, preserving the predicted ordering and separating all three under this conditional bootstrap. These intervals condition on one CNN initialization and one visual construction; they do not represent training-seed or dataset uncertainty. Midpoints remain grid summaries, not precisely observed continuous roots.

## Independent verification

All model/specification/prediction/source hashes match, ideal prediction precedes training, calibration prediction precedes test rendering/scoring, and new/prior background disjointness holds. All raw state/background/noise errors and bootstrap draws independently replay exactly. Separate active/inactive Gaussian calculations differ by at most 4.44e-16. Clean replay discrepancy 0. No test-driven threshold, model, tolerance or checkpoint changes occurred.

## What this adds and does not add

The observed image-code boundary moves when the learned toy geometry changes, in the predicted order and within the registered quantitative tolerance. This is stronger than merely reproducing a reversal with one fixed pentagon. It remains an engineered image-to-code transfer under the assumed noise channel. Exact conditional risk calculation after learning is not itself novel; the finite crossing predictions and controlled interventions are the evidence. No global optimality, spontaneous natural monosemanticity, pixel-noise robustness or ICML acceptance is established. No diffusion model or additional research branch was introduced.

## Reproduce and stopping

Use run_with_workspace_storage.ps1 with the existing Torch CPU environment. run.py requires the existing D: CIFAR cache and the saved learned-frequency recovery models, refuses to overwrite run_v1, and trains exactly four networks. verify.py uses NumPy/SciPy and does not import the runner. No downloads. Raw images/codes/draws, model weights, training histories, initial specifications, frozen predictions, state/background losses, bootstrap arrays and source snapshots are under run_v1. Figure crossing_transfer.png: horizontal axis code noise, vertical axis sharing-minus-mono summed detection error; black ideal prediction, green calibration prediction, dots held-out image simulations. No training or test point is omitted.

The bounded experiment is complete. No extra runs were needed. Derivation PDF section 8.52 and the n>m manuscript were updated with these results and limitations.


## Frequency notation clarification (2026-10-09)

Distinguish p_train from p_eval. The learned toy/image experiments in this folder train at p_train=.2; their horizontal frequency heatmaps sweep p_eval while preserving models and detectors. Fixed prescribed toy codes have no representation-training frequency. All five features have the same independent activation probability in each distribution, not heterogeneous p_i. A p_eval=.2 noise slice differs from a training-frequency sweep. Earlier figures remain archived; relabelled plots and the cross-experiment audit are in ../frequency_clarification_20261009/. Curve colors have method-specific meanings: read the caption. No raw values or frozen predictions were changed.
