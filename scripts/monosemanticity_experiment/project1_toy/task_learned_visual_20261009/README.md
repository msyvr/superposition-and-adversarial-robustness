# A boundary from task-trained visual codes

## Motivation, hypothesis and frozen plan

Previous CNN experiments received target coordinates from a fixed or learned toy dictionary. Here both CNNs learn from binary concept labels only. The question is whether clean calibration margins predict the sharing-versus-mono corruption crossing when code geometry emerges from the task. The saved PROTOCOL.md predates training. We expected a clean sharing advantage and a crossing, but did not assume an additive toy code would describe the entire learned risk curve.

## Settings

Five binary marks on existing CIFAR backgrounds; all 32 states per background. Two-dimensional code; existing CNN architecture. One common encoder initialization 20261110. Shared trains five unit linear heads (learned angles/thresholds), mono two fixed coordinate heads with learned thresholds and three always-absent outputs. Weighted binary cross-entropy, logit multiplier 5, Adam learning rate .005, batch size 128, 80 epochs, minibatch seed 20261111, no training noise or code targets. Final iterate only, no retries. The encoder has 34,642 parameters; shared adds 10 detector parameters, mono adds 2. Optimization minimizes a surrogate loss, not exact test-noise risk; completion is not a convergence/global-optimality certificate.

Training/calibration/test use 64/32/128 fresh backgrounds, excluding both previous visual studies, split seed 20261112. Renderer seeds20261113/14/15. Training p=.2. Both codes are centered using the full weighted training mean and normalized to centered training signal energy 2. This energy is NOT the earlier dictionary Frobenius-energy budget; absolute noise thresholds should not be compared as if the budgets were identical. Learned mono encoder content is not strictly constrained to omit other concepts; its decoder is constrained to read two separate coordinates and omit three outputs.

Before test rendering/scoring: freeze models, normalizers, heads, training affine fits, calibration curves/roots and hashes. Test Gaussian noise at the bottleneck;16draws per state/background, noise seed20261116. Noise grid .005:.005:.400 then .425:.025:1.500. Frequency heatmap .05:.025:.80 reweights states for the SAME frozen models trained at .2. Above .5 constant-absence omissions are not optimal prior-aware predictions.

## Outcomes, including failed criterion

Clean shared risk 0.333890; mono 0.600000; shared-minus-mono gap -0.266110. These are summed concept errors per input, not whole-image error probabilities.

|Prediction made before test|Predicted crossing|Observed bracket|Root error vs bracket midpoint|Max curve error at p=.2|Outcome|
|---|---:|---|---:|---:|---|
|Clean calibration margins|0.321641839|[0.315,0.320]|0.004141839|0.009425782|Crossing and curve criteria pass|
|Training-only affine code approximation|0.309517094|[0.315,0.320]|0.007982906|0.150566720|Crossing passes; full curve FAILS|

Registered crossing tolerance .025 and curve tolerance .03 summed errors. All 512 bootstrap replicates resolve a crossing, with conditional 95% root-midpoint interval [.3125,.3225]. The calibration root is within this interval but outside the observed fine-grid bracket. Approximate agreement, not exact line agreement. Bootstrap conditions on this one trained model pair and construction; it excludes initialization and dataset uncertainty.

The additive approximation explains most calibration code energy, but residual-energy fractions are .0347655(shared) and .0144214(mono). Small code residuals do not imply small threshold-detection errors. It misses the low-noise curve despite predicting the crossing within tolerance. This failure is retained, not rescued by fitting on test examples.

## Independent verification

verify.py independently reconstructs the model architecture, reloads the saved weights, regenerates clean test codes from saved images, replays every saved noisy loss and bootstrap draw, verifies frozen hashes/timing, checks split exclusions, and checks training energy and affine fits. Model-to-code and raw-loss replay discrepancies are 0. Independent active/inactive Gaussian probabilities retain actual head norms. Float32 trigonometric heads deviate from unit norm by at most 2.343e-8, producing a maximum formula discrepancy 2.311e-9; it is documented rather than claimed to be zero.

## Interpretation and stop

The prescribed-coordinate limitation is removed for this particular experiment: a task-trained visual encoder develops a clean advantage and a predictable code-noise crossing. This remains five synthetic marks on real backgrounds, two frozen linear-detector families, one initialization and Gaussian code noise. It does not establish naturally occurring semantic features, ordinary pixel robustness, causal monosemanticity, a universal boundary or new Gaussian probability theory. Some of the eventual high-noise advantage follows from keeping omitted mono outputs constant. The scientific evidence is the finite predicted crossing and held-out curve, not crossover existence alone.

The two-network experiment is complete. No seed/architecture search or retraining. A larger claim about naturally learned semantics or pixel corruption needs a separate protocol; it is not asserted here.

## Reproduction and files

Run with the existing Torch environment through the root run_with_workspace_storage.ps1 launcher. All caches and outputs route to D:. No downloads. run.py refuses to overwrite run_v1. For a fresh replay copy this folder to a new folder UNDER the workspace while keeping its depth; keep the original run_v1 intact. The utility source is visual_learned_boundaries_20261009/run.py; its hash is archived with the prediction. Run verify.py with the same Torch runtime. Raw images, states, code arrays, weights, noise, losses, bootstrap arrays, prediction records and source snapshots are in run_v1. boundary.png has simulation colors, black calibration equality contour and dashed green training-affine equality contour; the right panel shows the p=.2 slice. Failed gates remain in results.json. Full mathematical assumptions and derivation are added as Section 8.53 of the derivations PDF.


## Frequency notation clarification (2026-10-09)

Distinguish p_train from p_eval. The learned toy/image experiments in this folder train at p_train=.2; their horizontal frequency heatmaps sweep p_eval while preserving models and detectors. Fixed prescribed toy codes have no representation-training frequency. All five features have the same independent activation probability in each distribution, not heterogeneous p_i. A p_eval=.2 noise slice differs from a training-frequency sweep. Earlier figures remain archived; relabelled plots and the cross-experiment audit are in ../frequency_clarification_20261009/. Curve colors have method-specific meanings: read the caption. No raw values or frozen predictions were changed.
