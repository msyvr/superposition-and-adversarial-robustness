# Meeting brief — verified results, 14 October

We completed a bounded batch using existing data and four additional CNN trainings. Full reproducibility and limitations are in README.md and TEACHER_REVIEW.md. The new derivations and results are Section27 of the research notes.

## What to report

- Our trained CNN result reproduces across three initializations at p=.20. Predictions .321642/.300217/.309281 versus observed [.320,.325]/[.300,.305]/[.305,.310]; all original crossing/curve tolerances pass. This is a calibration-margin prediction for Gaussian bottleneck noise, using constrained readouts and a BCE training surrogate.
- We corrected the pentagon comparison by matching training-fitted resource proxies. At p=.20, equal fitted dictionary energy2 gives pentagon .171085 versus CNN [.130,.135]. The learned code has unequal concept strengths and does not simply become the pentagon after rescaling. Because the dictionary is an approximation to a nonlinear CNN, these are declared proxy comparisons, not exact amplitude equality for every feature.
- Pixel noise is different: only one of three initializations reverses by sigma=.40. We cannot claim reproducible input-noise transfer. The tested noise is clipped Gaussian on images with synthetic marks; it is not arbitrary natural-image corruption.
- A small dispute-plan instrument check shows mean effective count increases23.81% when identical known orthogonal data is scaled from1to4. Baseline count/reconstruction validation passes. This supports checking measurement scale, not a claim that either paper is wrong. Objective scale/penalty correspondence holds, but finite trained counts fail5% agreement for2/3seeds at scale4. TopK is a prototype and its normalized reconstruction varies with seed/scale; the full published TopK recipe still needs implementation.

## Decisions for the meeting

1. Boundary plan: should the next claim concern how measured learned geometry predicts crossings, rather than requiring freely trained encoders to reproduce the fixed pentagon? Fair-decoder controls remain necessary before a broad robustness claim.
2. Dispute plan: can the next milestone be the exact two published instruments on one common real-model representation, with within-model scale controls, before starting the full adversarial-training sweep?
3. Agree the main paper question and owners before broadening either grid. The current batch supplies evidence for that choice, not a finished main-track contribution.

## Still not completed

- Boundary: optimal/prior-aware threshold control; second-load sweep; heterogeneous CNN probabilities; new independent image datasets.
- Dispute: full original TopK recipe; geometry-removal/control cases; three-arm adversarial toy reproduction; same-real-model trend comparison; preregistered primary adversarial-training slope analysis.
- No new diffusion/recursive-training experiment and no NCSA job were run. No result was discarded or rescued with extra settings.
