# Latest status

The follow-up optimization repair is complete: see [RECOVERY_RESULTS.md](RECOVERY_RESULTS.md). All18 final models now pass the local joint-gradient/calibration criteria;15 reversals remain, with no reversal for the three p=.5 cases. The original batch and its failures are preserved below.

# Learned-frequency comparison, n=5,m=2

## Motivation and fixed design

Test whether the previous prescribed-code boundary survives learned directions, energy allocation and calibrated scalar detectors. PROTOCOL.md predates all computation and states the question, derivation link, budget and stopping rule. Six frequencies (.10,.20,.35,.50,.65,.80), three starts each, population-risk training at sigma=.02, energy2. Every representation and detector freezes before independent test draws. Only the frequency changes between panels; models train separately per frequency. All starts are retained.

## Outcomes, including failures

15/18 codes have meaningful exact clean-to-noisy reversals on the registered grid; all three p=.50 codes have no reversal through sigma1.5. All other five frequencies show reversals in all three tested codes. Positive-noise formula agreement is 7.11e-15; independently replayed positive-noise Monte Carlo means/SEs differ by at most 0. Energy checks and frozen hashes/timing pass.

However, only 7/18 final codes meet the post-calibration joint-gradient diagnostic. The initial objective takes a minimum against constant predictions, producing flat regions; some runs take no optimization steps. The later scalar threshold calibration can greatly improve risk without reoptimizing geometry. Initial solver-success flags do not certify final joint optimality, and even a small gradient can describe a flat local plateau. No frequency has three post-calibration stationary starts with a reversal. The intended strong training-selection conclusion is NOT established.

The original strict all-noise replay gate FAILED: maximum discrepancy 0.033300, confined to zero-noise threshold ties. The verifier's independently ordered matrix products resolve some exact/near-exact scores differently. Original programs, raw results, failed verifier and its log remain preserved. Diagnostic margin envelopes count every abs(margin)<=1e-12 detection as either right or wrong; 18/18 codes still have upper clean-gap bound below -.01 under this diagnostic. These are numerical sensitivity envelopes, not interval-certified exact clean risks. Positive-noise heatmaps remain independently verified.

|p|Start|Joint iterations|Archived clean gap (tie-sensitive)|Max noisy gap|First crossing bracket|Final gradient|Clean-gap envelope upper|
|---|---|---:|---:|---:|---|---:|---:|
|0.10|0|6|-0.205900|0.837893|[0.225, 0.250]|1.16e-17|-0.205900|
|0.10|1|69|-0.142640|0.935146|[0.050, 0.075]|0.269|-0.142640|
|0.10|2|17|-0.210310|0.887723|[0.125, 0.150]|0.317|-0.210310|
|0.20|0|5|-0.252800|0.555171|[0.250, 0.275]|6.93e-17|-0.252800|
|0.20|1|91|-0.232960|0.657953|[0.050, 0.075]|0.00845|-0.232960|
|0.20|2|110|-0.361600|0.604369|[0.150, 0.175]|0.0173|-0.361600|
|0.35|0|5|-0.331002|0.246707|[0.200, 0.225]|1.13e-10|-0.331002|
|0.35|1|59|-0.253008|0.262499|[0.075, 0.100]|0.313|-0.253008|
|0.35|2|103|-0.455000|0.245158|[0.125, 0.150]|0.235|-0.455000|
|0.50|0|2|-0.437500|-0.143087|none|1.13e-15|-0.250000|
|0.50|1|65|-0.468750|-0.120486|none|0.149|-0.468750|
|0.50|2|86|-0.656250|-0.138415|none|4.75e-07|-0.656250|
|0.65|0|0|-0.331002|0.246707|[0.200, 0.225]|4.57e-15|-0.331002|
|0.65|1|185|-0.311762|0.255085|[0.150, 0.175]|0.00835|-0.311762|
|0.65|2|28|-0.218713|0.230122|[0.175, 0.200]|0.0708|-0.218713|
|0.80|0|0|-0.252800|0.555171|[0.250, 0.275]|4.62e-17|-0.252800|
|0.80|1|17|-0.095040|0.666543|[0.050, 0.075]|0.422|-0.095040|
|0.80|2|0|-0.306560|0.602441|[0.075, 0.100]|0.388|-0.306560|

## Interpretation

The boundary survives beyond one hand-picked dictionary in the tested frozen codes with training-calibrated thresholds. This is evidence for the declared frozen-detector experiment, not global optimum selection or robustness under optimal test-noise-aware decoding. No image training was performed.

A structural feature explains why a reversal is expected once clean sharing wins: all five learned heads have finite thresholds, so their errors tend to .5 each as noise goes to infinity. Mono has two finite-threshold heads and three prior-optimal constants. With c=min(p,1-p), its limiting risk is 1+3c versus2.5 for the learned code. Thus the limiting gap is1.5-3c, positive except atp=.5. This predicts an eventual reversal if sharing is better at a positive small noise and the same detectors stay frozen; it does not predict the finite crossing location. Atp=.5 the limit iszero and does not force a crossing. This elementary diagnostic is fully derived in section.tex and the derivation PDF; it is not offered as a new general theorem.

The strong result remains incomplete for one specific reason: final geometry/decoder joint stationarity has not been established across starts. The bounded batch ends here, as registered. A further optimization experiment would need a separately written protocol addressing this issue, not more widths, datasets, or selected favorable seeds.

## Reproduction and files

run.py runs the complete registered experiment into a fresh run_v1 and refuses to overwrite an archive. verify_first_attempt.py and verification_first_attempt_log.txt preserve the failed strict verification. verify.py independently checks positive-noise probabilities and raw simulations and reports zero-noise sensitivity plus post-calibration gradients. It imports the runner only for the analytic-gradient diagnostic; risk/replay computations are independent implementations. The diagnostic verification does not alter models, predictions or original results.

Use the workspace storage launcher with installed NumPy,SciPy,Matplotlib. run_v1 contains all models, initial parameters, loss traces, six raw test-draw files, frozen hashes, predictions, risks, standard errors and plots. risk_curves.png has exact lines and independent MC dots; zero-noise points are sensitive as disclosed. learned_boundary.png excludes sigma0 and shows six trained frequencies, not a dense training sweep; black contours interpolate between them. No additional runs or model selection occurred after test scoring.
