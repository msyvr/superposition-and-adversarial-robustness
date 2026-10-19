from pathlib import Path
import json, shutil

H=Path(__file__).resolve().parent;R=H.parents[1];O=H/'run_v1'
d=json.loads((O/'results.json').read_text());v=json.loads((O/'independent_verification.json').read_text())
assert v['status']=='verified'
readme='''# A boundary from task-trained visual codes

## Motivation, hypothesis and frozen plan

Previous CNN experiments received target coordinates from a fixed or learned toy dictionary. Here both CNNs learn from binary concept labels only. The question is whether clean calibration margins predict the sharing-versus-mono corruption crossing when code geometry emerges from the task. The saved PROTOCOL.md predates training. We expected a clean sharing advantage and a crossing, but did not assume an additive toy code would describe the entire learned risk curve.

## Settings

Five binary marks on existing CIFAR backgrounds; all32 states per background. Two-dimensional code; existing CNN architecture. One common encoder initialization20261110. Shared trains five unit linear heads (learned angles/thresholds), mono two fixed coordinate heads with learned thresholds and three always-absent outputs. Weighted binary cross-entropy, logit multiplier5, Adam.005, batch128,80epochs, minibatch seed20261111, no training noise or code targets. Final iterate only, no retries. The encoder has34642 parameters; shared adds10 detector parameters, mono adds2. Optimization minimizes a surrogate loss, not exact test-noise risk; completion is not a convergence/global-optimality certificate.

Training/calibration/test use64/32/128 fresh backgrounds, excluding both previous visual studies, splitseed20261112. Renderer seeds20261113/14/15. Training p=.2. Both codes are centered using the full weighted training mean and normalized to centered training signal energy2. This energy is NOT the earlier dictionary Frobenius-energy budget; absolute noise thresholds should not be compared as if the budgets were identical. Learned mono encoder content is not strictly constrained to omit other concepts; its decoder is constrained to read two separate coordinates and omit three outputs.

Before test rendering/scoring: freeze models, normalizers, heads, training affine fits, calibration curves/roots and hashes. Test Gaussian noise at the bottleneck;16draws per state/background, noise seed20261116. Noise grid .005:.005:.400 then .425:.025:1.500. Frequency heatmap .05:.025:.80 reweights states for the SAME frozen models trained at .2. Above .5 constant-absence omissions are not optimal prior-aware predictions.

## Outcomes, including failed criterion

Clean shared risk0.333890; mono0.600000; shared-minus-mono gap -0.266110. These are summed concept errors per input, not whole-image error probabilities.

|Prediction made before test|Predicted crossing|Observed bracket|Root error vs bracket midpoint|Max curve error at p=.2|Outcome|
|---|---:|---|---:|---:|---|
|Clean calibration margins|0.321641839|[0.315,0.320]|0.004141839|0.009425782|Crossing and curve criteria pass|
|Training-only affine code approximation|0.309517094|[0.315,0.320]|0.007982906|0.150566720|Crossing passes; full curve FAILS|

Registered crossing tolerance .025 and curve tolerance .03 summed errors. ALL512 bootstrap replicates resolve a crossing, with conditional95% root-midpoint interval [.3125,.3225]. The calibration root is within this interval but outside the observed fine-grid bracket. Approximate agreement, not exact line agreement. Bootstrap conditions on this one trained model pair and construction; it excludes initialization and dataset uncertainty.

The additive approximation explains most calibration code energy, but residual-energy fractions are .0347655(shared) and .0144214(mono). Small code residuals do not imply small threshold-detection errors. It misses the low-noise curve despite predicting the crossing within tolerance. This failure is retained, not rescued by fitting on test examples.

## Independent verification

verify.py independently reconstructs the model architecture, reloads the saved weights, regenerates clean test codes from saved images, replays every saved noisy loss and bootstrap draw, verifies frozen hashes/timing, checks split exclusions, and checks training energy and affine fits. Model-to-code and raw-loss replay discrepancies are0. Independent active/inactive Gaussian probabilities retain actual head norms. Float32 trigonometric heads deviate from unit norm by at most2.343e-8, producing a maximum formula discrepancy2.311e-9; it is documented rather than claimed to be zero.

## Interpretation and stop

The prescribed-coordinate limitation is removed for this particular experiment: a task-trained visual encoder develops a clean advantage and a predictable code-noise crossing. This remains five synthetic marks on real backgrounds, two frozen linear-detector families, one initialization and Gaussian code noise. It does not establish naturally occurring semantic features, ordinary pixel robustness, causal monosemanticity, a universal boundary or new Gaussian probability theory. Some of the eventual high-noise advantage follows from keeping omitted mono outputs constant. The scientific evidence is the finite predicted crossing and held-out curve, not crossover existence alone.

The two-network experiment is complete. No seed/architecture search or retraining. A larger claim about naturally learned semantics or pixel corruption needs a separate protocol; it is not asserted here.

## Reproduction and files

Run with the existing Torch environment through the root run_with_workspace_storage.ps1 launcher. All caches and outputs route to D:. No downloads. run.py refuses to overwrite run_v1. For a fresh replay copy this folder to a new folder UNDER the workspace while keeping its depth; keep the original run_v1 intact. The utility source is visual_learned_boundaries_20261009/run.py; its hash is archived with the prediction. Run verify.py with the same Torch runtime. Raw images, states, code arrays, weights, noise, losses, bootstrap arrays, prediction records and source snapshots are in run_v1. boundary.png has simulation colors, black calibration equality contour and dashed green training-affine equality contour; the right panel shows the p=.2 slice. Failed gates remain in results.json. Full mathematical assumptions and derivation are added as Section8.53 of the derivations PDF.
'''
for a,b in {'all32':'all 32','initialization20261110':'initialization 20261110','multiplier5':'multiplier 5','Adam.005':'Adam learning rate .005','batch128,80epochs':'batch size 128, 80 epochs','seed20261111':'seed 20261111','has34642':'has 34,642','adds10':'adds 10','adds2':'adds 2','use64/32/128':'use 64/32/128','splitseed20261112':'split seed 20261112','energy2':'energy 2','risk0.333890':'risk 0.333890','mono0.600000':'mono 0.600000','ALL512':'All 512','conditional95':'conditional 95','are0':'are 0','most2.343':'most 2.343','discrepancy2.311':'discrepancy 2.311','Section8.53':'Section 8.53'}.items():readme=readme.replace(a,b)
(H/'README.md').write_text(readme,encoding='utf8')
review='''# Teacher review: relevance, proof and stopping

Paper-critical gap addressed: prior CNNs were taught code coordinates. This test uses task labels and learns the code/head parameters. The code and protocol agree on two models, one initialization,80epochs, frozen calibration prediction and held-out evaluation. No restarts or checkpoint selection.

Proof: conditional Gaussian error identity is exact for an arbitrary frozen deterministic encoder and linear head with Gaussian noise added afterwards. It does not require additive feature coding. An empirical calibration average estimates test risk; it is not a theorem of calibration/test equality. Actual head norms are retained by independent verification, with float32 discrepancy explicitly recorded.

Controls: matching centered training signal energy makes this comparison interpretable but differs from toy dictionary energy. Shared/mono have five/two trained tasks and different detector families. This is a declared constrained-code comparison, not isolation of monosemanticity as a single cause. The mono encoder itself may encode additional concepts; its readout has the omission constraint. Unit heads alone do not certify semantic monosemanticity.

Results: calibration crossing and full curve pass. Training affine approximation crossing passes but full curve fails. No universal or exact-black-contour claim. Only one trained pair. High-noise asymptotics favor the mono constant outputs, so a reversal is partially structural and does not alone establish a novel general mechanism. Finite-noise prediction is the relevant test.

Stop: record this controlled result and its mixed additive transfer. Do not spend another round searching seeds, geometries or architectures to erase failure. This strengthens the controlled visual section but is not an ICML acceptance assessment or a completed natural-model transfer.
'''
(H/'TEACHER_REVIEW.md').write_text(review,encoding='utf8')
tex=r'''
\section{A robustness boundary from task-trained visual codes}
\label{sec:task-trained-visual}
\textbf{Question and scope.} Previous image encoders received target coordinates
from toy dictionaries. Here two CNNs learn directly from five binary concept
labels through a two-dimensional bottleneck, without code-coordinate targets.
We test whether a clean-calibration prediction of the frozen decoder's risk
transfers to unseen visual examples. A separate additive approximation checks
how much of the original toy explanation remains quantitatively adequate.
These are controlled numerical results, not a global-optimality theorem.

\subsection{Training and resource assumptions}
Use the preceding CNN architecture, with 34,642 encoder parameters. The shared
decoder has five unit directions parameterized by angles and five thresholds;
the mono decoder reads two coordinate directions with learned thresholds and
predicts absence for three omitted concepts. The shared decoder adds ten
parameters and mono adds two. The mono encoder is not constrained to contain
only two concepts; its decoder has the explicit storage/readout restriction.
One common encoder initialization is used. Adam has learning rate $.005$,
batch size 128, and 80 epochs, with final-iterate evaluation. No training noise
or code-target loss is used. Training minimizes weighted binary cross-entropy
of logits $5(v_i^\top h-t_i)$, averaged over five retained tasks for sharing
and two for mono. It is a surrogate detection objective, not minimization of
the exact corrupted test risk. All epochs finish; this does not prove stationarity.

For a raw encoder $f$ and independent training backgrounds $a$, define
\[
 \bar f=\frac1{N_{\rm tr}}\sum_a\sum_b P_{.2}(b)f(I_{a,b}),\qquad
 E_f=\frac1{N_{\rm tr}}\sum_a\sum_bP_{.2}(b)
             \|f(I_{a,b})-\bar f\|^2.
\]
Assuming $E_f>0$, freeze $h(I)=\sqrt{2/E_f}\,[f(I)-\bar f]$ after training.
Substitution gives centered training signal energy exactly two. Training uses
batch-weighted versions of this centering and normalization; evaluation uses
only the frozen full-training constants. This is \emph{signal-energy matching},
not the previous dictionary constraint $\|W\|_F^2=2$. Crossing scales must not
be compared across those budgets as if the normalizations were identical.

There are 64 training, 32 calibration and 128 test backgrounds, disjoint from
both preceding visual studies. Each has all 32 binary states of the same five
synthetic marks. The initialization, split, rendering and noise seeds are in
the saved protocol. Training is at $p=.2$; evaluation-frequency sweeps reweight
the frozen state-conditioned predictions, rather than retraining at each $p$.

\subsection{Conditional derivation and additive approximation}
Let $b_i$ be the true label and $I_{a,b}$ a clean image. With frozen $h,v_i,t_i$
and independent $\xi\sim\mathcal N(0,\sigma^2I_2)$,
\[
 z_i=v_i^\top[h(I_{a,b})+\xi],\qquad
 \mu_{a,b,i}=v_i^\top h(I_{a,b}),\qquad
 z_i\mid I_{a,b}\sim\mathcal N(\mu_{a,b,i},\sigma^2\|v_i\|^2).
\]
For $\sigma>0$ and $\|v_i\|>0$, a present concept is missed with probability
$\Phi((t_i-\mu_{a,b,i})/(\sigma\|v_i\|))$, whereas an absent concept is falsely
activated with probability $\Phi((\mu_{a,b,i}-t_i)/(\sigma\|v_i\|))$. Therefore
\[
 e_{a,b,i}=\Phi\!\left(-\frac{(2b_i-1)(\mu_{a,b,i}-t_i)}
                                      {\sigma\|v_i\|}\right).
\]
For a group $A$ of clean backgrounds the exact conditional average is
\[
 R_A(p,\sigma)=\frac1{|A|}\sum_{a\in A}\sum_b P_p(b)
                      \sum_{i\in D}e_{a,b,i}+|C_0|p.
\]
Zero noise uses strict deterministic threshold decisions, and omitted outputs
retain their constant-absence loss. Detector errors may be dependent; linearity
of expectation permits this sum. Applying the identity to calibration examples
predicts a test curve without test labels or corrupted test scores. The identity
is exact conditional on those calibration images; its transfer to a fresh
population is empirical, not guaranteed by this derivation. This is the reused
Gaussian-conditioning identity, not a new probability theorem.

The distinct additive prediction fits $\tilde h(b)=c+Wb$ to clean training codes
by weighted least squares. With rows $X_b=(1,b^\top)$, state means
$Y_b=N_{\rm tr}^{-1}\sum_a h(I_{a,b})$, and
$Q=\operatorname{diag}(P_{.2}(b))$, minimizing
$\|Q^{1/2}(XC-Y)\|_F^2$ gives the normal equation
$X^\top QXC=X^\top QY$. Since all state probabilities are positive and $X$
has full column rank, its solution is
\[
 C=(X^\top QX)^{-1}X^\top QY.
\]
The implementation uses a least-squares solver rather than forming the inverse.
Substitute $\tilde h(b)$ into the same frozen-detector formula. This approximation
does not retrain detectors or use test codes. Its adequacy must be tested
separately from that of the calibration prediction.

\subsection{Frozen predictions, outcomes and failed criterion}
Freeze models, training normalizers, detectors, affine fits and prediction hashes
before rendering or scoring test images. Test uses 16 paired Gaussian draws per
state/background. Noise spacing is $.005$ through $.4$, then $.025$ through
$1.5$. The primary test is at $p=.2$. Require a negative clean gap and a predicted
root within $.025$ of the observed crossing-bracket midpoint. A supporting
full-curve criterion requires maximum gap error at most $.03$ summed errors.
\begin{center}\small
\begin{tabular}{lrrrr}
\toprule
Prediction & Root & Observed bracket & Root error & Max curve error\\
\midrule
Calibration margins & .321642 & [.315,.320] & .004142 & .009426\\
Training affine code & .309517 & [.315,.320] & .007983 & .150567\\
\bottomrule
\end{tabular}
\end{center}
Held-out clean risk is $.333890$ for sharing and $.600000$ for mono, a gap of
$-.266110$. The calibration prediction passes both criteria. The affine
approximation passes the crossing-location test but \textbf{fails the full-curve
criterion}. Its low-noise mismatch is preserved. Calibration residual-energy
fractions are $.0347655$ for sharing and $.0144214$ for mono; small representation
residuals do not guarantee small threshold-detection risk discrepancies.

All 512 paired background bootstraps resolve a crossing, with conditional
95\% bracket-midpoint interval $[.3125,.3225]$. The calibration root is inside
that interval but outside the finer observed bracket. Thus agreement is
approximate. These intervals do not include training-seed or dataset variation.
The full frequency heatmap is an evaluation sweep for models trained only at
$.2$; above $.5$, fixed absent outputs are not optimal constant-prior predictions.

\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{../project1_toy/task_learned_visual_20261009/run_v1/boundary.png}
\caption{Task-trained visual codes. Left: held-out simulated shared-minus-mono
error over evaluation frequency and Gaussian bottleneck noise; blue favors
sharing and red favors mono. Black is the frozen calibration equality contour;
dashed green is the training affine-code approximation. Right: the primary
$p=.2$ slice, displaying the additive approximation's low-noise failure.}
\end{figure}

\textbf{Independent verification and interpretation.} Frozen hashes, split
exclusions and prediction-before-test timing pass. Independent reconstruction
of the CNNs from saved weights reproduces test codes exactly; noisy losses and
bootstrap draws also replay exactly. Actual float32 head norms differ from one
by at most $2.343\times10^{-8}$. Retaining actual norms in the independent Gaussian
formula changes computed gaps by at most $2.311\times10^{-9}$, explicitly recorded.
Both normalized training energies equal two to numerical precision.

The coordinate-target restriction is removed in this controlled visual test:
task-label training yields a finite-noise crossover predictable from calibration
margins. The weaker additive description has a documented full-curve failure.
The experiment uses one initialization, synthetic concepts on real backgrounds,
constrained readouts and Gaussian code noise. It does not isolate monosemanticity
as a causal variable or establish robustness to ordinary pixel corruption.
At extreme noise, five finite shared heads approach risk $5/2$, while two mono
heads plus three absent outputs approach $1+3p$. Hence reversal existence alone
is partly structural; the finite crossing prediction is the relevant evidence.
Stop after this two-model test without searching extra seeds or architectures.
Code, protocol, arrays and verification are preserved under
\path{project1_toy/task_learned_visual_20261009/}.
'''
(H/'section.tex').write_text(tex,encoding='utf8')
source=R/'research_notes/volume2.tex';s=source.read_text(encoding='utf8')
assert r'\label{sec:task-trained-visual}' not in s
shutil.copy(source,H/'volume2_before.tex')
s=s.replace(r'\chapter{Project 2: the correct meaning of the covariance recursion}',tex+'\n'+r'\chapter{Project 2: the correct meaning of the covariance recursion}',1)
source.write_text(s,encoding='utf8')
with (R/'project1_toy/plan.md').open('a',encoding='utf8') as f:
    f.write('\n\n## 2026-10-09: task-label-trained visual boundary\n\nTwo CNNs completed the registered protocol with no target code coordinates. Clean risks .333890 shared and .600000 mono. Frozen calibration root .321641839 vs held-out bracket [.315,.320], error .004141839; max curve error .009425782. Both registered criteria pass. Training-only affine approximation root .309517094 passes crossing tolerance but full-curve error .150566720 FAILS .03 criterion. Calibration affine residual fractions .0347655/.0144214. All512 bootstrap roots resolved; conditional interval [.3125,.3225]. Independent hashes/timing/split checks, saved-weight code replay, all raw losses and bootstrap replay pass; actual-norm Gaussian discrepancy2.311e-9 is recorded. Budget now centered training signal energy2, NOT dictionary energy; mono readout restriction is not a causal semantic certificate. One initialization, synthetic marks, code noise. Full assumptions/reused derivation and failed gate integrated into volume2 Section8.53. Stop this bounded test; no rescue runs. Files: project1_toy/task_learned_visual_20261009/.\n')
print('Documentation and derivation source updated; full-curve failure retained.')
