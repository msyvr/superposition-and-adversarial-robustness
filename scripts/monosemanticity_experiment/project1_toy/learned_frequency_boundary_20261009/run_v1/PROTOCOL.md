# Bounded learned-frequency test: n=5, m=2

Written before training or test generation. This experiment addresses the prescribed-geometry / restricted-readout weakness in Project 1, using its existing finite-state Gaussian detection risk. No image-network or novelty claim is tested.

## Question and smallest useful test

Does a representation learned for low-noise concept detection retain a clean advantage that reverses under larger code noise, when the mono comparator also has energy allocation and prior-aware detectors? Train separately at p in [0.10,0.20,0.35,0.50,0.65,0.80]. At each p run exactly three starts: a pentagon and two seeded random dictionaries (20261060,20261061). Include every start, without choosing a test winner. The pentagon is an initialization, not a geometry constraint.

## Shared assumptions

Five independent Bernoulli(p) concepts; two code dimensions; total encoder energy 2; summed errors for all five concepts; Gaussian code noise; training sigma=0.02, inherited from the existing detection-trained test. Train on exact population risk (all 32 states), not a sampled training dataset. Evaluation uses independently generated Bernoulli states and Gaussian draws. Both representation and detectors freeze before test sampling. Nothing retrains at test noise levels.

## Learned model and comparator

Learn five angles, five energy logits and five thresholds. Unit readout directions remain tied to encoder column directions: arbitrary nonlinear/untied decoders are not tested. Column lengths are sqrt(2*softmax(logits)); logits bounded [-12,12], thresholds [-4,4]. Use L-BFGS-B with analytic derivatives, maxiter=1500, maxls=50, ftol=1e-12, gtol=1e-7. Each concept may instead take the better constant prediction (absence if p<=0.5, presence otherwise), selected by its training risk. The objective minimizes each detector's risk against that constant option. This code family permits effective omission and is not labeled polysemantic simply because it is unconstrained.

After joint optimization, numerically calibrate each scalar threshold at training noise, evaluating derivative roots from a fixed grid around all state means plus a uniform grid, alongside the fitted threshold and constant options. This is a best-found threshold search, not a global certificate. Save joint-solver gradient/status and calibrated per-concept output choices separately. A calibration improvement does not certify joint stationarity of the final geometry.

Mono stores two orthogonal concepts and omits three (exchangeable concepts mean all subsets are equivalent). Optimize allocation e and 2-e using a 201-point grid on [0,2] and bounded refinement of every grid-local minimum, plus endpoints. Each stored scalar detector uses its analytic Gaussian Bayes threshold at training sigma; zero amplitude and omitted outputs use the better constant. This allocation result is numerical, not certified global optimality. Both models use the same total dictionary energy, not matched realized code variance.

## Frozen prediction and independent test

After all training, save dictionaries, heads, thresholds, constants, training histories, numerical status and SHA256 hashes. Compute exact risk differences on sigma=[0,0.025,...,1.50]. Freeze these predictions and crossing brackets before creating test draws. Per p sample 20000 independent states and 2D standard Gaussian draws with seed 20261062 plus frequency index. Save raw draws. Pair methods on the same draws; reuse draws across noise strengths, explicitly creating dependent cells. Save exact and Monte Carlo gaps and paired standard errors for every run and cell.

Numerical verification: check analytic gradients against finite differences at a nonstationary point (maximum absolute difference <=1e-5); independently rederive risk by separate active/inactive Gaussian branches; replay every saved Monte Carlo score; check energy, frozen hashes and timing. Use standard errors descriptively, not as a simultaneous confidence region.

## Outcome definitions and stopping

A meaningful exact reversal requires clean advantage Delta(0)<-0.01 and some positive-noise Delta>0.01. Record the first negative-to-positive grid bracket and whether independently simulated signs agree at both adjacent points (near-boundary uncertainty may prevent this). Also report confidence-separated evidence: a clean MC gap +3SE<0 and some noisy MC gap -3SE>0, described as pointwise diagnostics, not selection-adjusted inference. A start with all constant/omission outcomes or no reversal is retained. Solver success with projected gradient <=1e-5 is a local diagnostic only; unsettled runs cannot support an optimization conclusion. A robust training-frequency result requires all three starts at that p to show a meaningful reversal and pass the local joint-solver diagnostic; do not promote a single favorable start.

Stop after the 18 runs, six mono optimizations, finite-state prediction and independent evaluation. No extra frequencies, seeds, widths, noise laws or retries to obtain a reversal. If local convergence or detector calibration is inadequate, report that specific limitation. No rerun merely to erase an unfavorable result. Write findings to README and plan.md, show plots in chat, and integrate the experimental result into the derivation source/PDF. No new mathematical theorem is claimed.
