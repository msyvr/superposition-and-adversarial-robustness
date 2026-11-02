from pathlib import Path
import json,shutil
H=Path(__file__).resolve().parent;R=H.parents[1];O=H/'run_v1'
rows=json.loads((O/'results.json').read_text());ver=json.loads((O/'independent_verification.json').read_text())
checks=ver['post_calibration_checks'];count=sum(v['post_calibration_stationary'] for v in checks)
reversals=sum(r['meaningful_reversal'] for r in rows)
tie_robust=sum(v['clean_gap_envelope'][1]<-.01 for v in checks)
lines=[];texlines=[]
for r,v in zip(rows,checks):
    brackets=r['crossing_brackets'];cross='none' if not brackets else f"[{brackets[0][0]:.3f}, {brackets[0][1]:.3f}]"
    lines.append(f"|{r['p']:.2f}|{r['start']}|{r['iterations']}|{r['clean_gap']:.6f}|{r['maximum_noisy_gap']:.6f}|{cross}|{v['post_calibration_projected_gradient']:.3g}|{v['clean_gap_envelope'][1]:.6f}|")
    texlines.append(f"{r['p']:.2f} & {r['start']} & {r['clean_gap']:.5f} & {r['maximum_noisy_gap']:.5f} & {cross} & {v['post_calibration_projected_gradient']:.2g} " + chr(92)*2)
text=f'''# Learned-frequency comparison, n=5,m=2

## Motivation and fixed design

Test whether the previous prescribed-code boundary survives learned directions, energy allocation and calibrated scalar detectors. PROTOCOL.md predates all computation and states the question, derivation link, budget and stopping rule. Six frequencies (.10,.20,.35,.50,.65,.80), three starts each, population-risk training at sigma=.02, energy2. Every representation and detector freezes before independent test draws. Only the frequency changes between panels; models train separately per frequency. All starts are retained.

## Outcomes, including failures

{reversals}/18 codes have meaningful exact clean-to-noisy reversals on the registered grid; all three p=.50 codes have no reversal through sigma1.5. All other five frequencies show reversals in all three tested codes. Positive-noise formula agreement is {ver['max_formula_difference']:.3g}; independently replayed positive-noise Monte Carlo means/SEs differ by at most {ver['max_positive_noise_replay_difference']:.3g}. Energy checks and frozen hashes/timing pass.

However, only {count}/18 final codes meet the post-calibration joint-gradient diagnostic. The initial objective takes a minimum against constant predictions, producing flat regions; some runs take no optimization steps. The later scalar threshold calibration can greatly improve risk without reoptimizing geometry. Initial solver-success flags do not certify final joint optimality, and even a small gradient can describe a flat local plateau. No frequency has three post-calibration stationary starts with a reversal. The intended strong training-selection conclusion is NOT established.

The original strict all-noise replay gate FAILED: maximum discrepancy {ver['max_raw_replay_difference']:.6f}, confined to zero-noise threshold ties. The verifier's independently ordered matrix products resolve some exact/near-exact scores differently. Original programs, raw results, failed verifier and its log remain preserved. Diagnostic margin envelopes count every abs(margin)<=1e-12 detection as either right or wrong; {tie_robust}/18 codes still have upper clean-gap bound below -.01 under this diagnostic. These are numerical sensitivity envelopes, not interval-certified exact clean risks. Positive-noise heatmaps remain independently verified.

|p|Start|Joint iterations|Archived clean gap (tie-sensitive)|Max noisy gap|First crossing bracket|Final gradient|Clean-gap envelope upper|
|---|---|---:|---:|---:|---|---:|---:|
'''+ '\n'.join(lines)+f'''

## Interpretation

The boundary survives beyond one hand-picked dictionary in the tested frozen codes with training-calibrated thresholds. This is evidence for the declared frozen-detector experiment, not global optimum selection or robustness under optimal test-noise-aware decoding. No image training was performed.

A structural feature explains why a reversal is expected once clean sharing wins: all five learned heads have finite thresholds, so their errors tend to .5 each as noise goes to infinity. Mono has two finite-threshold heads and three prior-optimal constants. With c=min(p,1-p), its limiting risk is 1+3c versus2.5 for the learned code. Thus the limiting gap is1.5-3c, positive except atp=.5. This predicts an eventual reversal if sharing is better at a positive small noise and the same detectors stay frozen; it does not predict the finite crossing location. Atp=.5 the limit iszero and does not force a crossing. This elementary diagnostic is fully derived in section.tex and the derivation PDF; it is not offered as a new general theorem.

The strong result remains incomplete for one specific reason: final geometry/decoder joint stationarity has not been established across starts. The bounded batch ends here, as registered. A further optimization experiment would need a separately written protocol addressing this issue, not more widths, datasets, or selected favorable seeds.

## Reproduction and files

run.py runs the complete registered experiment into a fresh run_v1 and refuses to overwrite an archive. verify_first_attempt.py and verification_first_attempt_log.txt preserve the failed strict verification. verify.py independently checks positive-noise probabilities and raw simulations and reports zero-noise sensitivity plus post-calibration gradients. It imports the runner only for the analytic-gradient diagnostic; risk/replay computations are independent implementations. The diagnostic verification does not alter models, predictions or original results.

Use the workspace storage launcher with installed NumPy,SciPy,Matplotlib. run_v1 contains all models, initial parameters, loss traces, six raw test-draw files, frozen hashes, predictions, risks, standard errors and plots. risk_curves.png has exact lines and independent MC dots; zero-noise points are sensitive as disclosed. learned_boundary.png excludes sigma0 and shows six trained frequencies, not a dense training sweep; black contours interpolate between them. No additional runs or model selection occurred after test scoring.
'''
(H/'README.md').write_text(text,encoding='utf8')
(H/'TEACHER_REVIEW.md').write_text(f'''# Review: proof, interpretation and stopping

The finite-state Gaussian formula is reused, not newly discovered. Independent positive-noise computations and raw replay pass, but the original all-noise numerical gate fails at threshold ties. This failure is retained and cannot be relabeled a full pass. Clean risk ranges remain a numerical sensitivity diagnostic, not a proof of the exact sign at arbitrary floating-point ties.

The local objective min(detector loss, constant loss) can mask gradients. Scalar recalibration can activate previously ignored heads and move to a different branch. Consequently the original local convergence flag is insufficient for the final calibrated model. Only {count}/18 final gradients meet1e-5; some stationary points are flat plateaus. The six-frequency robust training-selection objective is unmet.

The new high-noise limit uses finite fixed thresholds, nonzero unit heads, isotropic Gaussian code noise and three prior-optimal constant mono outputs. Each threshold head tends to error1/2 for either label; constants stay at min(p,1-p). Summing proves the stated limit. Continuity for positive noise plus a negative risk gap at some positive noise implies an eventual crossing for p!=.5. It says nothing about finite-noise location, optimized geometry, or a detector allowed to change with noise. These qualifications are essential.

Paper-critical conclusion: learned-code reversals are real for the tested finite-noise curves, but this batch does not close the joint-optimization gap. Do not call it an optimized phase diagram or a new real-model result. Stop the registered batch; do not hide its numerical/optimization failures behind15/18 reversals.
''',encoding='utf8')
section=r'''
% BEGIN LEARNED FREQUENCY 20261009
\section{Compressed learned-frequency experiment with calibrated frozen detectors}
\paragraph{Question and protocol.}
The fixed-code boundary is extended to $n=5,m=2$ encoders trained separately
at $p\in\{.10,.20,.35,.50,.65,.80\}$. Three predeclared starts per frequency
use a pentagon and two random dictionaries. Angles, energy allocation and
thresholds train on the exact 32-state detection risk at $\sigma_{\rm train}=.02$.
Energy is fixed at2, and readout directions remain tied to normalized columns.
The alternative is two orthogonal stored concepts with numerically optimized
energy allocation and three constant predictions, each choosing the more likely label.
Scalar stored-concept thresholds use the Gaussian Bayes formula at training noise.
Both representations and detectors freeze before evaluation. These are toy
encoders, not image-network training or arbitrary nonlinear decoders.

\subsection{Risk and optimization assumptions}
For a unit head $v_i$, let $\mu_i(b)=v_i^TWb$. For positive test noise,
\[
R=\sum_b p^{|b|}(1-p)^{5-|b|}\sum_{i:\,d_i\text{ finite}}
\Phi\!\left(-\frac{(2b_i-1)(\mu_i(b)-t_i)}{\sigma}\right)
+\sum_{i:\,d_i\text{ constant}}\Prb(d_i\ne b_i).
\]
Conditioning on each state makes the score Gaussian with the stated mean
and variance $\sigma^2$; taking its appropriate one-sided tail and summing
proves the identity. It is the existing risk formula, not a new theorem.
Training minimizes each head's risk against the better constant. The minimum
creates flat branches, so a zero gradient need not mean a useful geometry has
been learned. Subsequent scalar threshold recalibration can activate a head
and change the gradient with respect to geometry. We therefore check final
post-calibration gradients separately from solver-success flags.

\subsection{Complete numerical outcomes}
\begingroup\small
\begin{longtable}{rrrrlr}\toprule
$p$ & Start & Clean gap & Max noisy gap & Crossing bracket & Final gradient\\\midrule\endhead
TABLE
\bottomrule\end{longtable}\endgroup
The clean column preserves the archived computation and is sensitive to
threshold ties. Fifteen codes reverse advantage; all three $p=.5$ cases do not
reverse on the tested noise grid. Only COUNT final post-calibration gradients
meet $10^{-5}$, and this is a local diagnostic, not a global certificate.
No frequency supplies three such stationary runs with a reversal.

All predictions, model hashes and risk curves precede independent test
sampling: 20,000 Bernoulli states and paired Gaussian draws per frequency.
The positive-noise probability discrepancy is FORMULA and raw positive-noise
simulation replay discrepancy is REPLAY. The original all-noise verification
failed with maximum discrepancy FAILURE, caused by zero-noise threshold ties
and differing floating-point multiplication orders. Its failed log and code
are preserved. Allowing either outcome when a score is within $10^{-12}$ of
a threshold leaves TIEROBUST clean-gap upper envelopes below $-.01$.
These envelopes diagnose numerical sensitivity; they are not exact-arithmetic certificates.
No result is overwritten and the strict original verification is not called a pass.

\begin{figure}[htbp]\centering
\includegraphics[width=\textwidth]{../project1_toy/learned_frequency_boundary_20261009/run_v1/learned_boundary.png}
\caption{Positive-noise learned-code comparison. Colors are independent sampled
errors, black contours use conditional risks. There are only six trained
frequencies; contour lines interpolate between those frequencies. Numerical
agreement validates conditional risk, not final joint optimality.}
\end{figure}

\subsection{Why a frozen-decoder reversal can be structurally expected}
\paragraph{Assumptions.} Suppose all five learned outputs use nonzero unit
heads and finite thresholds, while mono uses two such heads and three constants
chosen by the prior. Dictionaries and thresholds are fixed and finite as
$\sigma\to\infty$. Set $c=\min(p,1-p)$.
\paragraph{Derivation.} For each state and finite-threshold head,
\[
\lim_{\sigma\to\infty}
\Phi\left(-\frac{(2b_i-1)(\mu_i(b)-t_i)}{\sigma}\right)=\Phi(0)=\tfrac12.
\]
There are finitely many states, so this limit commutes with the sum. Each
constant head retains error$c$, independently of noise. Hence
\[
\lim R_L=\tfrac52,\qquad \lim R_M=1+3c,\qquad
\boxed{\lim\Delta=\tfrac32-3\min(p,1-p).}
\]
For $p\ne1/2$ the limit is positive. If $\Delta(\sigma_0)<0$ for some
\emph{positive} $\sigma_0$, the finite Gaussian sum is continuous on
$(0,\infty)$, and the intermediate value theorem gives at least one later
crossing. No continuity at zero-noise tied thresholds is assumed. For$p=1/2$
the limit is zero and does not require a crossing. A constant-switching decoder
allowed to adapt to test noise violates the frozen-threshold assumption.
This standard limiting argument explains why observing a reversal alone is
weaker than predicting its finite location. It is not an optimal-code theorem.

\paragraph{Review and stopping.}
The registered batch establishes reversals for several calibrated frozen codes
and correctly predicts their finite-noise risk curves. It does not close the
training-selection question: final joint optimization is incomplete. No extra
seeds, widths, noise laws or datasets were added. The full source, protocol,
frozen evidence and failed/passing diagnostic records are in
\path{project1_toy/learned_frequency_boundary_20261009/}.
% END LEARNED FREQUENCY 20261009
'''
section=section.replace('TABLE','\n'.join(texlines)).replace('COUNT',str(count)).replace('FORMULA',f"${ver['max_formula_difference']:.3g}$").replace('REPLAY',f"${ver['max_positive_noise_replay_difference']:.3g}$").replace('FAILURE',f"${ver['max_raw_replay_difference']:.5f}$").replace('TIEROBUST',str(tie_robust))
(H/'section.tex').write_text(section,encoding='utf8')
target=R/'research_notes/volume2.tex';old=target.read_text(encoding='utf8');marker=r'\chapter{Project 2: the correct meaning of the covariance recursion}'
assert marker in old and '% BEGIN LEARNED FREQUENCY 20261009' not in old
shutil.copyfile(target,H/'volume2_before.tex')
target.write_text(old.replace(marker,section+'\n'+marker,1),encoding='utf8')
with (R/'project1_toy/plan.md').open('a',encoding='utf8') as f:
    f.write(f'\n\n## 2026-10-09: learned-frequency n5/m2 batch\n\n18 fixed starts over six training frequencies, calibrated frozen detectors, energy2. {reversals}/18 have finite-noise reversals; p=.5 has none on tested range. Independent positive-noise risk/replay checks pass. Original zero-noise replay fails at threshold ties (max {ver["max_raw_replay_difference"]:.5f}); diagnostic clean-gap envelopes retain advantage for {tie_robust}/18. Only {count}/18 final post-calibration gradients meet1e-5. Constant-option plateaus and subsequent calibration prevent claiming joint optimization across starts. Strong training-selection objective not met; no extra experiments appended. High-noise fixed-detector limit explains why reversal existence alone is insufficient; full derivation added to volume2. See learned_frequency_boundary_20261009/README.md and TEACHER_REVIEW.md.\n')
print('Documented outcomes; stationary',count,'tie robust',tie_robust)
