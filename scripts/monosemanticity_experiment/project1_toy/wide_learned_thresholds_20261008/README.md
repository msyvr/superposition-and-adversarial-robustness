# Jointly learned directions and thresholds: sufficient-width control

## Motivation and pre-run prediction

The preceding fixed-midpoint experiment selected weak negative overlap. This registered test lets thresholds learn too, to distinguish useful coding from compensation for a restricted decoder. All other settings are unchanged: five independent binary concepts,p=.2,training code noise .1,total energy2,equal column norm sqrt(.4),tied unit heads,m5/m6,and the same three random initial directions per width. This is a linear toy encoder; no CNN is trained here.

Before running, PROTOCOL.md predicted the orthogonal code with prior-aware thresholds is globally best within this family. The proof conditions on independent interference and averages scalar detection risks; it is a standard noisy-detection argument specialized to our assumptions, not a claim of a new general theorem.

## All six outcomes

Analytic threshold .3381470044597721 (read exact stored value in results.json). Analytic total risk .0030667763354141065. Joint training reaches this bound within4e-14. All runs have rank5,energy2,zero clean error and successful local-gradient checks. Maximum remaining pair overlap is7.071e-7. Contrast: previous fixed-threshold learning selected overlap about-.02177,risk.003486295766797; fixed orthogonal midpoint risk.003913505645006.

|m|Seed|Training risk|Max overlap|Max frozen evaluation gap|Strict1e-8 grid coincidence|
|---|---|---:|---:|---:|---|
|5|20261050|0.003066776335453|7.07e-07|1.08e-07|False|
|5|20261051|0.003066776335417|1.07e-07|1.08e-07|False|
|5|20261052|0.003066776335426|2.26e-07|2.63e-07|False|
|6|20261050|0.003066776335426|3.02e-07|3.64e-08|False|
|6|20261051|0.003066776335418|1.46e-07|5.8e-08|False|
|6|20261052|0.003066776335420|2.21e-07|6.44e-08|False|

The strict whole-grid1e-8 coincidence flag is false for all6. The largest remaining exact evaluation gap is 2.63380840693e-07; these small residuals are retained, not rounded to zero. Training gradients and threshold errors are finite. In the proved exactly orthogonal limit with the same thresholds, curves coincide identically. Tiny sign changes from numerical residuals are not a phase boundary. No rerun was introduced to erase them.

## Verification and what this means

Independent verify.py checks the analytic Bayes threshold/risk,finite-state risk at every grid point,finite-difference gradients,energy,norms,hashes,timing,and replays every saved Monte Carlo draw. Formula discrepancy 1.18e-14;raw replay0. Sampling cells share draws. Different orthogonal orientations use different projections of the same sampled Gaussian, so paired Monte Carlo gaps need not be zero draw-by-draw even when expected risks match.

The earlier weak-overlap improvement does not survive decoder learning. Under independent concepts,isotropic code noise,equal column norms and tied heads,orthogonal coding plus fitted thresholds is globally optimal when m>=n. This does not invalidate the earlier fixed-code heatmaps; it limits their interpretation. It says nothing yet about learned real-image semantics,correlated concepts,input corruption,unequal allocation or arbitrary nonlinear decoders. It does not provide a new real-model crossover.

## Reproduce and stop

run.py archives training and evaluation in a fresh run_v1 and refuses to overwrite it. Copy run.py,verify.py,PROTOCOL.md into a fresh folder for replication using run_with_workspace_storage.ps1 and the existing Torch/SciPy runtime. Outputs include all initial/final dictionaries,thresholds,training traces,statuses,frozen hashes,31 raw draw files and exact/Monte Carlo grids. No downloads. Figures: training_and_risk.png and learned_overlap.png. Full proof and complete code are appended to both editable research-note sources and PDFs. Stop after this bounded control; no extra settings or seeds were run.
