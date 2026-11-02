# Three learned-code boundaries through a visual encoder

## Question, mathematical connection, expectation

Does a CNN learning each of the three locally converged n5,m2 dictionaries trained at p=.2 preserve their different predicted corruption crossings? The exact finite-state Gaussian detection formula predicts the full risk curve conditional on each frozen dictionary and detector. We expect sharing to win clean and then lose, with crossings ordered start1 < start2 < start0 (prior brackets [.100,.125], [.125,.150], [.250,.275]). Imperfect perception may shift or merge crossings. This is the smallest test of geometry-dependent crossing location using the existing image pipeline.

Use ALL THREE p=.2 models from learned_frequency_boundary_20261009/recovery_v2 and their unchanged mono comparator. Freeze their hashes, exact ideal curves and roots BEFORE CNN training. These are numerical local solutions, not global optima. One CNN per learned code and one mono CNN (four networks total), identical architecture/initial weights/training settings. Target-code supervision imposes each learned toy geometry; this is not spontaneously learned visual semantics.

## Data and training fixed in advance

Existing CIFAR10 cache on D:, no downloads. Exclude every original visual_detection_boundary_20261008 training/calibration background from the new development pool, and its128 official-test backgrounds from the new test pool. With seed20261090 choose64 fresh official-training backgrounds for training,32 disjoint for calibration,128 fresh official-test backgrounds for test. Render the same five marks and all32 states, using render seeds20261093/94/96 for training/calibration/test, jitter+/-1 pixel,intensity.75-.95. Training weights Bernoulli(.2). Model is existing Conv3->8 k5 stride2,ReLU,Conv8->16 k3 stride2,ReLU,flatten,Linear1024->32,ReLU,Linear32->2. Same initialization20261092 and minibatch seed20261095 for allfour networks. Adam.005,80epochs,batch128,4CPUthreads,max300s/model. Final iterate, no test-selected checkpoints or extra seeds. Preserve every history. Targets Wb, original learned unit heads, thresholds and output modes; no recalibration of heads under test noise.

## Prediction and test

After training, compute calibration-conditional Gaussian risks from clean calibration image codes. Freeze source/protocol/models/ideal+calibration predictions before rendering or scoring current test images. Training failure/nonfinite loss stops test evaluation for all; a missing calibration crossing is recorded but does not censor the corresponding test result if training completed. No method is omitted.

Noise grid: .005,.010,...,.400 followed by .425,.450,...,1.500. Also report clean error separately. At test, use16 Gaussian draws per128backgrounds and32states, seed20261097, identical draws across allfour networks. Primary p=.2 scores; optional evaluation-frequency heatmaps use .05:.025:.80 by reweighting the same enumerated states, NOT retraining CNNs. Preserve raw states,images,codes,noise,state/background errors. New backgrounds were not used in earlier visual test; this is still one dataset/construction and one CNN initialization.

## Fixed criteria

Per learned code: (1) negative held-out clean gap, (2) observed negative-to-positive risk crossing, (3) ideal predicted root within.025 of observed bracket midpoint. Report calibration error separately; do NOT substitute calibration success for ideal success. Primary geometry-transfer success requires ALL THREE codes to pass. Also report predicted vs observed crossing ORDER for allthree. Paired background bootstrap512 draws,seed20261098: retain unresolved roots; require at least95% resolution per code for a resolved interval. Report95% root-midpoint intervals and pairwise midpoint-difference intervals, using the same bootstrap background indices across codes. If the first two crossings cannot be statistically separated, record unresolved order rather than claiming three distinct crossings. Brackets, not interpolated test roots, are observed quantities. No adjustment of tolerance/grid after scoring.

## Independent verification and stop

Verify prior/new split disjointness, frozen hashes and timing, raw Monte Carlo replay, Gaussian tail formulas with active/inactive branches, and bootstrap/prediction outcomes. Report zero-noise threshold sensitivity if present. Stop after these four networks and one evaluation. No retraining to rescue a missed root. Save results, failed gates, plots, code and a teacher interpretation. Add experiment and reused derivation assumptions to the derivation PDF. No new theoretical formula or novelty certification is asserted.
