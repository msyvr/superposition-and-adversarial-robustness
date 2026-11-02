# Task-trained image codes: bounded test

Written before training or scoring. Question: when an image encoder learns directly from five binary concept labels through a two-dimensional code, can clean calibration margins predict its sharing-versus-mono corruption boundary? No target code vectors, pretrained toy dictionary, auxiliary concept-prediction layer, or reconstruction supervision.

## Mathematical link and limits

Reuse the conditional Gaussian linear-detector identity. For frozen h(x), unit v_i and threshold t_i, the conditional error is Phi(-(2b_i-1)(v_i^T h(x)-t_i)/sigma). Average over clean calibration examples by state, then Bernoulli(p) state weights. This identity does not require additive h=Wb. Separately fit an affine additive code h approximately c+Wb to TRAINING codes only and compare its predicted curve against held-out observations. Success of calibration-margin prediction must not be presented as success of the additive toy approximation.

Nonlinear code energy is E_train ||h||^2=2 at p=.2, fixed by a post-training scalar normalizer. This is NOT the toy constraint ||W||_F^2=2. Both image models use the same measured-energy convention. A global translation is fixed by subtracting the weighted training code mean. During training, batch-weighted centering/normalization approximates this constraint; exact full-training constants are frozen afterwards. No test normalization.

## Fixed smallest experiment

Two existing CNN encoders, n=5,m=2, one common initialization seed20261110. Shared model has five learned unit linear heads parameterized by angles and learned thresholds, initialized at five equally spaced angles, thresholds zero. Mono uses the two coordinate heads for concepts0,1, learned thresholds; remaining three predictions fixed absent at p=.2. Mono is an architectural comparator, not a proof that its encoder internally represents only two concepts. Train on concept labels, weighted BCE of logits 5*(margin), Adam .005,80epochs,batch128, minibatch seed20261111, no training noise, four CPU threads, max300seconds/model. Shared averages loss over five tasks; mono over its two retained tasks. No alternative initialization, head search or checkpoint selection. Final iterate. Report final losses, clean risk and head geometry; do not claim global optimality or convergence merely because epochs finish.

Use existing CIFAR backgrounds and five synthetic marks/all32states. Seed20261112: choose64 train,32 calibration from official training and128 test from official test, excluding background IDs from BOTH earlier visual experiments. Renderer seeds20261113/14/15. Training/evaluation primary frequency p=.2. Evaluation-frequency heatmap p=.05:.025:.80 reweights the same states; it is NOT training at each p. Constants for omitted concepts stay absent even above .5; high-frequency plots are not optimal-prior comparisons.

After training freeze normalizers, heads, model weights, affine fits and clean-calibration predictions/hashes BEFORE rendering or scoring current test images. Preserve calibration failure/missing crossing. Abort only nonfinite/incomplete training. No additional fitting or threshold calibration after freeze.

## Test, criteria and stop

Sigma grid .005:.005:.400 then .425:.025:1.500; clean error separately. Gaussian bottleneck noise only,16draws/background/state, shared between models, seed20261116. Preserve codes/noise/raw losses. Primary gate: negative clean shared-minus-mono error, a predicted and observed negative-to-positive crossing, predicted root within .025 of observed bracket midpoint. Report affine-additive prediction separately under same tolerance. Also report full-curve maximum error; supporting criterion <=.03 summed errors at p=.2. Report weighted calibration affine residual ratio, not an arbitrarily relabelled pass/fail.

Bootstrap512 paired background draws seed20261117; unresolved crossings retained. Report interval only if >=95% roots resolve. No retraining if any gate fails; no switching primary predictor to the affine or test-derived formula. Plot observed frequency-noise heatmap with calibration zero contour and a dashed additive contour where each exists. No p-sweep or novel universal boundary claim beyond this conditional test.

Independently verify source/model/prediction hashes, split separation, prediction timing, raw losses, bootstrap and Gaussian active/inactive formula. Stop after the two networks and this evaluation. Integrate outcomes, assumptions and the reused conditional derivation into the derivations PDF. This is synthetic marks on real backgrounds, not natural CIFAR classification, diffusion or pixel robustness.
