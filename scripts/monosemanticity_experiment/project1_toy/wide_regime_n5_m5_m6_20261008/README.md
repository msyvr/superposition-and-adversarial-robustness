# Wide regime: five concepts, five/six available coordinates

Read PROTOCOL.md first. All storage is under this separate folder. This continues the same binary concept-detection loss, fixed midpoint heads, total target-code energy2 and Gaussian code noise. Mono stores all5 concepts; nothing is omitted. Overlap is full rank5 with normalized Gram .25I+.75C_pentagon; geometry is prescribed. m6 pads codes and heads with an unused sixth coordinate, not a learned width sweep.

## Fixed result

At p=.2, clean mono risk0; overlap .2448. Exact finite-state risk has a numerical crossing .3857360569171105. Mono wins below it, overlap above it in the evaluated range. This reverses the direction seen when scarce capacity makes mono omit concepts. High-noise overlap benefit is specific to midpoint detectors: the negative off-diagonal sum biases predictions toward absence when concepts are rare. It does not prove overlap is better with optimal/prior-aware decoding.

Orthogonal rotation gives identical exact risk; Monte Carlo curves need not be identical draw-by-draw unless noise is rotated too. m6 padding produces zero prediction disagreements. Independent enumeration difference <=1.34e-15; full saved-draw replay discrepancy0. Full-rank overlap has no clean threshold ties. 99.73% overlap grid cells within3SE, largest4.52SE; shared draws/cells correlated, not simultaneous confidence claims.

## Controlled visual result

Same marks, backgrounds, splits, training settings as earlier; five output coordinates instead of2. Three seeds fixed before training, all final iterates retained. Primary prediction criterion was maximum p=.2 empirical-minus-calibration risk-gap error <=.03, fixed before runs. This differs explicitly from the previous clean-sharing reversal gate because mono is expected to win clean here.

|Seed|Clean overlap-minus-mono gap|Calibration root|Observed bin|Max curve prediction error|Pass|
|---|---:|---:|---|---:|---|
|20261030|0.25046250|0.40584030|0.375-0.400|0.02125851|True|
|20261031|0.24975500|0.38364958|0.375-0.400|0.01588742|True|
|20261032|0.25866750|0.37380766|0.350-0.375|0.01926161|True|

All3 train80epochs, prospective predictions precede held-out scoring and independent raw replay passes. Ideal root lies in the first2 crossing bins, but NOT seed20261032's [.350,.375] bin; its distance to midpoint is .023236, within previous .05 crossing tolerance. Thus do not claim exact ideal agreement in all seeds. Calibration predictions are .40584,.38365,.37381; first prediction is also outside its observed bin, despite passing tolerance. No independent-data or spontaneous geometry claim.

## Threshold-tie erratum

The embedded rank2 pentagon has20 exact midpoint ties across the32states/5targets. Raw floating-point clean risk is unstable to evaluation order. Under the stated strict rule (equal means absent), mathematically tie-consistent p=.2 clean risk is .4496; the earlier .40352 and this run's raw .39328 are archived machine-tie outputs, not exact clean risks. Positive-noise formula and .17108537 original crossing are unaffected because Gaussian equality has probability0. MATH_CHECK.json records the tie-aware result separately. Original raw runs are preserved.

## Reproduction and scope

fixed.py generates a fresh fixed_run (do not overwrite archive), verify_fixed.py replays it, check_math.py checks finite-state/asymptotic calculations. prepare_visual.py creates3seed folders from the existing original visual runner; those generated run.py/verify.py files are saved and executable independently. Use the workspace storage launcher and existing torch/scipy runtime. document.py is authoring only; do not rerun against already-integrated documents. Code, raw bits/noise/images, model checkpoints, histories, prediction hashes, results and verifications are retained. No data download was necessary. The first launcher failed from missing SciPy before scientific computation; execution then used the existing research runtime.

This completes the registered comparison, not optimal storage, freely selected geometry, a full n/m law or input-corruption transfer. No novelty/main-track claim follows automatically. Stop after these settings.
