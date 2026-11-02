# Training selects concept directions at sufficient width

Read PROTOCOL.md, then run_v1/results.json and independent_verification.json. This is the bounded follow-up to the prescribed n5,m5/m6 dictionaries. Training here receives known binary concepts and directly learns linear encoder directions: it does not train a CNN from images.

## What was held fixed and what was learned

Five independent Bernoulli(.2) concepts, total encoder energy2, each column norm sqrt(.4), tied unit-direction heads, fixed midpoint threshold sqrt(.4)/2, Gaussian code noise .1 in training. Directions alone are learned. No orthogonality penalty or target dictionary. Six local optimisations from three predetermined independent starts at each m. Frozen matrices precede evaluation. This is noise-aware training at one setting, not clean-only training or retraining at every heatmap cell.

## Results, all final iterates

|m|Seed|Training detection risk|Clean risk|Rank|Evaluation crossing at p=.2|
|---|---|---:|---:|---:|---:|
|5|20261050|0.003486295767|0.0|5|0.071532761|
|5|20261051|0.003486295767|0.0|5|0.071532749|
|5|20261052|0.003486295767|0.0|5|0.071532763|
|6|20261050|0.003486295767|0.0|5|0.071532760|
|6|20261051|0.003486295767|0.0|5|0.071532763|
|6|20261052|0.003486295767|0.0|5|0.071532753|

Orthogonal reference training risk .00391350564500637; all six learned risks about .003486295766797, a 10.9163% relative decrease (absolute .000427209878). All final normalized Gram offdiagonals are approximately -.0217717. These are weakly overlapping full-rank directions, not dimension-forced superposition. All six local stationarity checks pass. Same Gram and risks across m5/m6 reflect rotational freedom and available dimension, not six statistically independent datasets or a global optimality proof.

At p=.2 the positive-noise equality is about .07153276. Both codes have zero clean error. The orthogonal code is better at small positive noise; learned coding is better above the equality in the tested range. Thus there is a boundary, but not a strictly better learned clean model: this is a noise-aware tradeoff under specified heads.

## Verification and interpretation

verify.py independently enumerates the risk, replays all saved raw Monte Carlo draws, checks hashes and prediction timing, energy, rank and finite-difference gradients. Results are in run_v1/independent_verification.json. A symmetric Gram family provides an exact explanation: with p<.5, fixed midpoint heads and positive noise, the derivative of risk with respect to common overlap at orthogonality is positive, so slight negative overlap improves risk. This is a feature-frequency/decoder effect; no superiority over a trained or Bayes-optimal decoder is established. All-concept orthogonal representation remains feasible. Neuron monosemanticity is basis dependent; unit Gram overlap is the measured geometry here.

## Figures and reproduction

learned_heatmaps.png: simulated error gap, p horizontally, evaluation sigma vertically, black exact finite-state equality. Color limits +/- .05 saturate stronger gaps. Geometry was trained once at p=.2,sigma=.1. learned_slice.png is a zoom of the existing exact curve at p=.2. learned_grams.png includes diagonal1; the small negative offdiagonals are easier to see numerically than on this scale.

run.py saves matrices, optimiser statuses, traces and raw bits/noise in a new run_v1, refusing to overwrite existing data. To rerun, copy scripts and protocol to a fresh folder and use run_with_workspace_storage.ps1 with the existing Torch/SciPy runtime. verify.py does not import run.py. Full code and derivations are integrated into the research notes and derivation companion. Stop after the six registered runs: no seed hunting, extra widths or real-image claim.
