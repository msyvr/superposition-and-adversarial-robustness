# Bounded pre-meeting analysis and scale pilot

Written before running these new analyses. Existing results are already known; these are follow-up analyses, not fresh confirmations conceived before earlier experiments.

## Boundary question

Does matching declared resource conventions bring the task-label CNN crossing close to the fixed pentagon, and is an additive concept dictionary an adequate account of the trained CNN?

Use all three archived task-training conditions .10/.20/.40, all existing development/test codes, fixed heads and thresholds. No training, new checkpoint selection or new test images. Estimate an intercept and five concept directions by weighted least squares on TRAIN codes only, with independent Bernoulli state probabilities at each training frequency. Report all column norms, pairwise cosines, train/calibration/test residual energies. These are fitted directions, not a claim that the nonlinear encoder has an exact dictionary.

Two rescalings: (A) total fitted five-column dictionary energy two for each model; (B) RMS amplitude one over concepts with finite readouts (five for shared, first two for mono). In B report energy outside those readout concepts rather than assuming absence. Scale BOTH codes and thresholds; heads unchanged. This preserves clean decisions. Measure exact calibration and test-conditional Gaussian risk after scaling, plus directly replay saved Gaussian draws at rescaled code noise. Compare against fixed pentagon and two-orthogonal-column mono at equal dictionary energy, or equal stored-concept amplitude, respectively. Original centered-code coordinates already absorb centering; for the ideal mono code explicitly subtract its state-weighted mean and adjust thresholds consistently. No percentile trimming or fitted curve from test scores.

Use original noise grid and first negative-to-positive crossing, reporting all roots detected on the grid as well. Report the difference from the ideal crossing; the mentor's one-bin prediction is assessed against the actual archived noise bin and against the frozen .025 tolerance separately. These new rescaled comparisons are post hoc; do not relabel them as the original registered passes. Independently recompute least-squares coefficients using Bernoulli covariance identity and risk using a separate state loop, check transformed clean decisions and raw-loss replay. Stop after these six comparisons. Do not force an exact geometry interpretation if additive residuals are material.

## Dispute pilot question

Can a scale change alone alter the effective-feature-count measurement on fixed, known data? This tests instrument sensitivity, not whether two adversarial-training studies are explained by scale.

Smallest validation data: five independent concepts, known orthogonal dictionary in five dimensions, activation rates [.02,.05,.10,.20,.40], independent Uniform[0,1] amplitudes. Seed 2026101401; 8192 training and 4096 held-out examples. The true latent mean-activation shares and effective count are available from the known generating law. Unequal rates are intentional for this instrument check; this is not a heterogeneous-CNN boundary experiment.

Use the published tied ReLU SAE architecture and loss (MSE + lambda mean absolute latent activity), dictionary20, lambda .1. Compare input scales [.5,1,2,4] and original inputs with lambda [.2,.1,.05,.025], 3 paired initial seeds, fixed 150 full-batch Adam epochs at .001. Initial weights paired, biases zero. Save every final model, loss traces, learned norm/usage, held-out reconstruction normalized by input energy, and entropy count. No early stopping, rescue seeds or selecting epochs. Check scale-penalty objective correspondence at explicitly mapped parameters independently; optimization agreement is an observation, not guaranteed by the objective identity. Report whether count changes by more than within-condition seed variability; do not call an effect causal for adversarial training. Also compute held-out truth-based count to distinguish literal five concepts from usage-weighted effective count.

A small TopK tied-SAE control uses k=2, dictionary20 on the same data/scales/seeds with reconstruction-only loss, 150epochs Adam .001. This follows the published TopK concept but is NOT a reproduction of Gorton's full architecture/auxiliary loss. Label it a prototype control; inspect finite-training scale effects rather than claiming exact training invariance. Stop after this pilot; no adversarial network training or model downloads. Outcome at this tiny orthogonal validation may not transfer to overlapped codes or real activations. If a clear sensitivity exists, next step is the same check on one fixed real representation with the exact published instrument; if not, do not assert the scale explanation.

## Storage and delivery

All outputs in this folder; old run files and claude_agent remain untouched. Code, raw arrays, snapshots, result JSON, verification, plots, README and a scientific teacher review. Integrate any new mathematical explanation with assumptions and derivations into volume2.tex and its PDF, plus a meeting-readable summary of both outcomes. No Git push without the existing upload exclusions and a concrete need.
