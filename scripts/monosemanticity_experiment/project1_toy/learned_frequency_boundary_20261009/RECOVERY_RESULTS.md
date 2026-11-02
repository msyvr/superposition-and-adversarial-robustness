# Recovery: learned n=5,m=2 frequency--noise boundary

## Why this was run

The first batch's final detector calibration invalidated many joint-convergence flags. RECOVERY_PROTOCOL.md specifies a training-only repair, registered before this new batch: same18 initializations/frequencies, same energy and noise, joint finite-detector objective without clipping against constant predictions, and up to8 rounds alternating numerical scalar calibration and joint optimization. The original run_v1, failed verifier and first results are unchanged. This is a recovery after examining v1 failures, not an independently conceived confirmatory experiment.

## Completed result

All 18/18 final models pass the registered joint-gradient and calibration-gain diagnostics (maximum gradient 1.46e-06). Only1 or2 rounds were needed; no extra restarts. These are local numerical solutions, not global optima or necessarily isolated minima. In particular, pentagon starts can remain on flat stationary regions.

All18 models activate finite detectors for allfive concepts. 18/18 retain clean advantage even when scores within1e-12 of a threshold are resolved unfavorably in the numerical sensitivity envelope. 15/18 reverse that advantage under positive test noise, at p=.10,.20,.35,.65,.80 for allthree starts. Allthree p=.50 runs have no reversal through sigma1.5. All represented concepts, including mono's omitted ones, count toward error. Every test-time detector and representation is frozen.

|p|Start|Training risk|Clean-gap envelope upper|Max noisy gap|First exact crossing bracket|Final projected gradient|Rounds|
|---|---|---:|---:|---:|---|---:|---:|
|0.10|0|0.094112|-0.205900|0.837893|[0.225, 0.250]|4.74e-18|1|
|0.10|1|0.095171|-0.204830|0.782248|[0.150, 0.175]|7.89e-08|1|
|0.10|2|0.070761|-0.229300|0.872645|[0.075, 0.100]|1.24e-07|1|
|0.20|0|0.347287|-0.252800|0.555171|[0.250, 0.275]|2.93e-17|1|
|0.20|1|0.423089|-0.179200|0.607002|[0.100, 0.125]|9.51e-07|2|
|0.20|2|0.251367|-0.348800|0.580790|[0.125, 0.150]|1.18e-07|1|
|0.35|0|0.720198|-0.331002|0.246707|[0.200, 0.225]|4.45e-15|1|
|0.35|1|0.673869|-0.377423|0.267909|[0.125, 0.150]|5.03e-07|2|
|0.35|2|0.695333|-0.360369|0.247346|[0.150, 0.175]|1.44e-06|2|
|0.50|0|1.093750|-0.250000|-0.143087|none|1.76e-16|1|
|0.50|1|1.075897|-0.468750|-0.136605|none|1.46e-06|1|
|0.50|2|0.816912|-0.687500|-0.139268|none|8.57e-07|1|
|0.65|0|0.720198|-0.331002|0.246707|[0.200, 0.225]|4.57e-15|1|
|0.65|1|0.673869|-0.377422|0.267909|[0.125, 0.150]|3.24e-07|2|
|0.65|2|0.695333|-0.360369|0.247346|[0.150, 0.175]|9.26e-07|2|
|0.80|0|0.347287|-0.252800|0.555171|[0.250, 0.275]|4.62e-17|1|
|0.80|1|0.423089|-0.179200|0.607002|[0.100, 0.125]|1.07e-06|2|
|0.80|2|0.251367|-0.348800|0.580791|[0.125, 0.150]|5.23e-07|1|

## Independent checks

Positive-noise risk discrepancy 7.11e-15; positive-noise raw Monte Carlo replay discrepancy 0; energy discrepancy 4.44e-16. All frozen hashes match; fresh test draws were created after predictions. Independent scores use a different multiplication order. The maximum all-noise discrepancy is 0.000000; the recovery passes this numerical replay check too. Threshold ties can nevertheless make exact clean point estimates sensitive to other roundoff paths; the clean advantage is supported by the unfavorable-tie envelope. This is not a rigorous floating-point interval certificate.

## What this establishes

The ordering boundary persists for locally optimized, calibrated frozen codes across five tested frequencies and three starts each. It is not confined to one prescribed pentagon or midpoint thresholds. The p=.50 countercase is retained. The mathematics predicts risk conditional on the learned code; it does not predict which local solution training selects. Crossing locations differ across starts: do not collapse them into one universal phase boundary. Six frequency samples support a coarse map, not a dense training sweep.

For p=.2 the predicted brackets are [.250,.275], [.100,.125], and [.125,.150], depending on initialization. Both models' thresholds are calibrated at training noise .02 and frozen; test-noise-aware optimal decoders are not being compared. The finite-threshold high-noise limit already derived in section.tex explains why a later reversal is expected once low-noise sharing wins for p!=.5. Therefore the finite crossing location and geometry dependence carry more information than reversal existence alone.

No image/CNN was trained in this recovery. It strengthens the learned toy-model evidence and resolves the first batch's post-calibration convergence failure. It does not establish an ICML contribution by itself, global optimality, or naturally learned visual semantics. Stop this bounded experiment: the original18 starts were repaired, not extended with favorable settings.

## Reproduce

recover.py depends on run.py's model/calibration utilities and the original saved initialization arrays. It refuses to overwrite recovery_v2. verify_recovery.py uses separate probability and simulation code, and imports recover.py only for gradient diagnostics. Use NumPy,SciPy,Matplotlib with the workspace storage launcher. The recovery folder archives source, protocol, all model parameters and stages, predictions, hashes, fresh raw draws, simulation means/SEs and both figures. The first-run records remain in run_v1. Source and interpretation are recorded in the updated derivation PDF section8.51.4.
