from pathlib import Path
import json,shutil,hashlib
H=Path(__file__).resolve().parent;R=H.parents[1];O=H/'run_v1'
d=json.loads((O/'results.json').read_text());v=json.loads((O/'independent_verification.json').read_text());assert v['status']=='verified'
rows=d['outcomes'];table=[];tex=[]
for r in rows:
 b=r['observed_bracket'];table.append(f"|{r['start']}|{r['ideal_root']:.9f}|{r['calibration_root']:.9f}|[{b[0]:.3f},{b[1]:.3f}]|{r['ideal_error']:.6f}|{r['clean_gap']:.6f}|{r['passed']}|")
 tex.append(f"{r['start']} & {r['ideal_root']:.6f} & {r['calibration_root']:.6f} & [{b[0]:.3f},{b[1]:.3f}] & {r['ideal_error']:.6f} " + chr(92)*2)
readme='''# Visual transfer of three learned n5,m2 boundaries

## Motivation and prediction

The original visual study taught a CNN one prescribed pentagon. This experiment uses all three p=.2 dictionaries from the locally converged recovery experiment, with their learned thresholds and energy allocation. The question is whether the three different mathematically predicted crossing locations survive image-to-code learning. The expected ordering was start1 < start2 < start0. PROTOCOL.md predates training; the ideal roots and code hashes were frozen before training; calibration predictions before test scoring.

## Fixed design

Four CNNs (three shared targets, one common mono target), same initialization 20261092, minibatch seed 20261095, existing architecture, Adam learning rate .005, 80 epochs, batch size 128. All four completed 80 epochs, no restarts. Five synthetic marks on existing CIFAR backgrounds. New 64 training / 32 calibration / 128 test backgrounds exclude the original study's background IDs. All 32 states rendered. Training at p=.2, target dictionary energy 2. Test Gaussian noise is added at the 2D code, not pixels. Heads and thresholds remain frozen. This is a controlled transfer of learned TOY geometries into supervised CNN code targets, not free discovery of visual semantics.

## Results

|Code start|Ideal root (pretraining)|Calibration root|Observed bracket|Ideal-to-midpoint error|Clean risk gap|Registered pass|
|---|---:|---:|---|---:|---:|---|
'''+ '\n'.join(table)+f'''

All three pass the predeclared absolute crossing-error tolerance .025 and retain negative held-out clean risk gaps. The ideal-to-midpoint errors are .00130,.00649,.00641. Importantly, ideal roots for starts 1 and 2 are outside their fine observed brackets (and above their root-midpoint bootstrap intervals), so this is approximate quantitative transfer, not exact fine-grid agreement. Calibration error is reported separately and is not substituted for ideal success.

All 512 paired background bootstrap replicates resolve a root for each code. Conditional 95% midpoint intervals: start0 [.2525,.2625],start1 [.1025,.1125],start2 [.1225,.1275]. The pairwise start2-minus-start1 midpoint interval is [.010,.020]; start0-minus-start2 [.130,.140]; start0-minus-start1 [.145,.155]. Every lower endpoint is positive, preserving the predicted ordering and separating all three under this conditional bootstrap. These intervals condition on one CNN initialization and one visual construction; they do not represent training-seed or dataset uncertainty. Midpoints remain grid summaries, not precisely observed continuous roots.

## Independent verification

All model/specification/prediction/source hashes match, ideal prediction precedes training, calibration prediction precedes test rendering/scoring, and new/prior background disjointness holds. All raw state/background/noise errors and bootstrap draws independently replay exactly. Separate active/inactive Gaussian calculations differ by at most {v['max_formula_discrepancy']:.3g}. Clean replay discrepancy 0. No test-driven threshold, model, tolerance or checkpoint changes occurred.

## What this adds and does not add

The observed image-code boundary moves when the learned toy geometry changes, in the predicted order and within the registered quantitative tolerance. This is stronger than merely reproducing a reversal with one fixed pentagon. It remains an engineered image-to-code transfer under the assumed noise channel. Exact conditional risk calculation after learning is not itself novel; the finite crossing predictions and controlled interventions are the evidence. No global optimality, spontaneous natural monosemanticity, pixel-noise robustness or ICML acceptance is established. No diffusion model or additional research branch was introduced.

## Reproduce and stopping

Use run_with_workspace_storage.ps1 with the existing Torch CPU environment. run.py requires the existing D: CIFAR cache and the saved learned-frequency recovery models, refuses to overwrite run_v1, and trains exactly four networks. verify.py uses NumPy/SciPy and does not import the runner. No downloads. Raw images/codes/draws, model weights, training histories, initial specifications, frozen predictions, state/background losses, bootstrap arrays and source snapshots are under run_v1. Figure crossing_transfer.png: horizontal axis code noise, vertical axis sharing-minus-mono summed detection error; black ideal prediction, green calibration prediction, dots held-out image simulations. No training or test point is omitted.

The bounded experiment is complete. No extra runs were needed. Derivation PDF section 8.52 and the n>m manuscript were updated with these results and limitations.
'''
(H/'README.md').write_text(readme,encoding='utf8')
(H/'TEACHER_REVIEW.md').write_text('''# Scientific and numerical review

The test directly addresses the last paper-critical extension proposed: does changing learned code geometry move the crossing after controlled visual encoding? All three targets were specified from the prior n5,m2 study without test selection. The comparison shares architecture, initialization, images, noise, energy budget and mono network; frozen learned heads differ by target as declared. Fresh background IDs strengthen held-out evaluation but not independent dataset generality.

All three predefined ideal-root gates pass and the paired background bootstrap preserves their order. Two ideal roots are outside their fine observed brackets and bootstrap intervals: report systematic transfer error, not exact equality. The threshold of.025 is larger than the smallest pairwise predicted separation, so the independent ordering analysis is essential and cannot be replaced by individual passes. The paired bootstrap preserves dependence through the shared mono network and shared backgrounds/noise. Intervals do not include CNN initialization variability or uncertainty in choosing local toy geometries.

The conditional-risk formula is valid for any fixed clean code h(x), with Gaussian scalar variance sigma^2||v||^2. Using target Wb before training is a prediction; substituting calibration codes gives a different empirical predictor. Their results are kept distinct. Source, hashes, splits, timing, raw scores and bootstrap replay have been independently checked. No new universal theorem is established. Four supervised CNNs do not constitute spontaneous mono/poly geometry learning. The bounded controlled-transfer result is complete; do not extrapolate it to pixel noise or natural semantics.
''',encoding='utf8')
section=r'''
% BEGIN VISUAL LEARNED BOUNDARIES 20261009
\section{Three learned-code boundaries transferred through visual encoding}
\paragraph{Registered question and expected result.}
Using all three locally converged $n=5,m=2$, $p=.2$ codes from the recovery,
test whether their distinct predicted crossing locations survive a CNN learning
their two-dimensional codes directly from images. The expected order is
start1, start2, start0. All targets and ideal roots are frozen before CNN
training, and calibration predictions before test scoring. This is a test
of geometry-dependent crossing locations, not only reversal existence.

\subsection{Design and conditional risk}
Four networks use the same existing architecture, initial weights,
minibatch order, Adam rate $.005$, batch128 and80epochs. All four complete
training without timeout or restart. There are64training,32calibration and
128test backgrounds, disjoint from the original visual experiment within
their respective official CIFAR splits. The same five synthetic visual
marks and all32 binary states are rendered with jitter and intensity variation.
Training weights use Bernoulli$(.2)$. One mono target and three shared targets
all have dictionary energy 2; this does not match total CNN weight norm.
Each target's learned readout directions, thresholds and modes remain frozen.
Gaussian noise is added to the code only. Initialisation is20261092, split
seed20261090 and minibatch seed 20261095; no seed is chosen after testing.

For a fixed image$x$ with known planted state$b$ and clean code$h(x)$,
\[
 v_i^T(h(x)+\sigma z)\sim
 \mathcal N\bigl(v_i^Th(x),\sigma^2\|v_i\|^2\bigr),\qquad z\sim\mathcal N(0,I_2).
\]
Therefore the conditional error for a nonconstant detector is exactly
\[
\Phi\left(-\frac{(2b_i-1)(v_i^Th(x)-t_i)}{\sigma\|v_i\|}\right).
\]
This follows by a one-sided Gaussian tail for$b_i=1$ and its complement for
$b_i=0$; linearity of expectation permits summing correlated detector errors.
Constant outputs contribute their actual label error. The ideal prediction
substitutes$Wb$; the calibration prediction substitutes independent clean
calibration-image codes. The former ignores perception error, while the latter
still requires calibration-to-test generalization. No new probability theorem
is claimed.

\subsection{Predictions and outcomes}
The noise grid is$.005:.005:.400$ followed by$.425:.025:1.500$.
Each background/state has16 shared Gaussian draws. The primary quantitative
gate is a negative clean gap and an observed crossing whose bracket midpoint
is within$.025$ of the pretraining ideal prediction, for all three codes.
Calibration agreement is separate. Every code is evaluated even if its
calibration crossing were absent; no such absence occurred.
\begingroup\small
\begin{tabular}{rrrrr}\toprule
Start & Ideal root & Calibration root & Observed bracket & Ideal error\\\midrule
TABLE
\bottomrule\end{tabular}\endgroup

Held-out clean summed risk differences are$-.248680$, $-.1236125$ and
$-.313240$ for starts0,1,2. All three registered ideal-root tests pass, with
errors$.00130$, $.00649$ and$.00641$. The latter two ideal roots are outside
their fine observed brackets and root-midpoint bootstrap intervals. Passing
the registered tolerance is therefore not exact contour agreement.

All 512 paired background bootstrap resamples resolve each crossing.
Conditional 95\% midpoint intervals are$[.2525,.2625]$, $[.1025,.1125]$,
and$[.1225,.1275]$ for starts0,1,2. Pairwise midpoint-difference intervals
are$[.010,.020]$ for start 2 minus start 1, $[.130,.140]$ for start 0 minus start 2 and$[.145,.155]$
for start 0 minus start 1. Thus the predicted ordering survives, with positive lower
endpoints under this bootstrap. These intervals condition on the trained
networks; they do not include training-seed or dataset variability. A bracket
midpoint is a grid statistic, not an exact measured root.

\begin{figure}[htbp]\centering
\includegraphics[width=\textwidth]{../project1_toy/visual_learned_boundaries_20261009/run_v1/crossing_transfer.png}
\caption{Three learned-code predictions through controlled visual encoding at
$p=.2$. Black: ideal geometry; green: calibration; points: held-out image
simulations. The fine grid resolves different crossings. Small systematic
departures from the ideal curves are retained. Code-noise robustness is tested;
ordinary pixel corruption is not.}
\end{figure}
Independent verification replays all saved state/background/noise errors and
bootstrap draws exactly; separate active/inactive Gaussian formulas agree to
$4.44\times10^{-16}$. Frozen hashes, pretraining prediction timing,
calibration-before-test timing and background disjointness pass.

\paragraph{Interpretation and stopping.}
Changing the learned toy geometry moves the controlled image-code boundary in
the predicted order and within a fixed quantitative tolerance. The CNN still
receives prescribed code targets: this is not naturally selected visual
monosemanticity or a pixel-noise test. The result strengthens controlled
transfer beyond the single pentagon, without establishing global optimality or
universal robustness. No additional seeds or models were run after seeing
test results. All code, models, predictions and raw arrays are preserved in
\path{project1_toy/visual_learned_boundaries_20261009/}.
% END VISUAL LEARNED BOUNDARIES 20261009
'''.replace('TABLE','\n'.join(tex))
(H/'section.tex').write_text(section,encoding='utf8')
vpath=R/'research_notes/volume2.tex';s=vpath.read_text(encoding='utf8');marker=r'\chapter{Project 2: the correct meaning of the covariance recursion}'
assert '% BEGIN VISUAL LEARNED BOUNDARIES' not in s
shutil.copyfile(vpath,H/'volume2_before.tex');vpath.write_text(s.replace(marker,section+'\n'+marker,1),encoding='utf8')
with (R/'project1_toy/plan.md').open('a',encoding='utf8') as f:
 f.write('\n\n## 2026-10-09: three learned-code crossings through CNN encoding\n\nFour fixed CNNs completed; same architecture/initialization, fresh64/32/128background split excluding original IDs. Predicted roots .258800,.113987,.128912; observed [.255,.260],[.105,.110],[.120,.125]. All ideal errors<=.00649 within registered .025. Predicted order survives; paired bootstrap separates all three, conditional on one initialization. Two ideal roots outside fine test brackets: transfer approximate. Independent Gaussian/replay/hash/split/bootstrap checks pass. Code targets prescribed, code noise only; no spontaneous visual geometry/pixel result. Saved visual_learned_boundaries_20261009/README.md; derivation section 8.52 and manuscript updated. Bounded experiment complete; no extra runs.\n')
# Incorporate the result into the already requested n>m manuscript.
paper=R/'output/overleaf/project1_n_gt_m_paper';p=paper/'main.tex';s=p.read_text(encoding='utf8')
shutil.copyfile(p,H/'manuscript_before.tex');shutil.copyfile(O/'crossing_transfer.png',paper/'figures/learned_visual_crossings.png')
addition=r'''
\subsection{Different learned geometries predict different visual crossings}
A subsequent bounded toy experiment trains separately at six frequencies
$p\in\{.10,.20,.35,.50,.65,.80\}$, with a pentagon and two random starts each.
Training uses energy 2 and noise $.02$, learning angles, allocation and
thresholds. An initial optimization/calibration sequence failed to establish
final joint stationarity. A separately registered recovery alternates scalar
calibration and joint finite-detector optimization, retaining all original
initializations. All 18 final models pass the local joint-gradient/calibration
criteria; this is not global optimality. Fifteen reverse ordering on the test
grid; the three $p=.5$ cases do not. Original failures and numerical clean-tie
diagnostics are retained. This establishes a learned-code comparison, not
prediction of the geometry an optimizer must select.

We then transfer all three $p=.2$ codes to image encoders. Four CNNs---one per
shared target and one common mono target---use the same architecture and
training settings as above, one fixed initialization, and new 64/32/128
training/calibration/test backgrounds excluding the original IDs. Ideal roots
are frozen before training; calibration roots before scoring test images.
All four complete 80 epochs. The noise grid has spacing$.005$ up to$.4$ and$.025$
thereafter. The quantitative criterion requires each ideal root to lie within
$.025$ of the observed bracket midpoint. All models and detectors are frozen.
\begin{table}[htbp]\centering\small
\begin{tabular}{rrrrr}\toprule
Start & Ideal root & Calibration root & Observed bracket & Ideal error\\\midrule
TABLE
\bottomrule\end{tabular}
\caption{Prospective geometry-dependent crossing predictions through image
encoding. All three pass the declared tolerance. Starts 1 and 2 have ideal roots
outside the fine observed brackets: transfer is approximate, not exact.}
\end{table}
The predicted order (start1, start2, start0) is preserved. Across 512 paired
background bootstraps, the 95\% midpoint-difference intervals are$[.010,.020]$
for start 2 minus start 1,$[.130,.140]$ for start 0 minus start 2, and$[.145,.155]$ for start 0 minus start 1.
These intervals condition on this trained model set and do not include
initialization variability. All held-out clean gaps are negative. Independent
raw-loss and bootstrap replay are exact; Gaussian formulas agree to
$4.44\times10^{-16}$.
\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{learned_visual_crossings.png}
\caption{Moving the controlled visual boundary by changing learned toy-code
geometry. Black lines are pretraining ideal predictions, green lines use
calibration images, and dots are held-out simulations. The targets impose the
toy geometries on the CNNs; these are not spontaneously learned natural concepts.}
\end{figure}
The resulting evidence concerns distinct crossing locations, beyond the
existence of a single reversal. It remains a controlled image-to-code
implementation under Gaussian bottleneck noise. In particular, finite frozen
heads approach error$1/2$ per concept at extreme noise, whereas omitted concepts
retain their constant-prediction errors. Thus reversal existence alone is
weaker evidence than predicting its finite location; adaptive test-noise-aware
decoding is outside this experiment.

'''.replace('TABLE','\n'.join(tex))
assert 'Different learned geometries predict different visual crossings' not in s
s=s.replace(r'\section{Interpretation and limits}',addition+r'\section{Interpretation and limits}',1)
s=s.replace('These results establish a controlled frequency--noise comparison', 'A further controlled visual test preserves the ordering of three learned-code crossing locations, with absolute prediction errors below 0.0065 under a registered tolerance of 0.025. These results establish a controlled frequency--noise comparison',1)
s=s.replace('No new training or experiment was run to assemble this manuscript.', 'The initial assembly used existing records; the subsequent learned-frequency recovery and three-code visual test are reported separately with their registered protocols.')
s=s.replace('the four archived figures', 'the archived figures')
s=s.replace(r'\item \path{project1_toy/visual_seed_replication_20261008/}: three additional runs, aggregate table and plot.',r'\item \path{project1_toy/visual_seed_replication_20261008/}: three additional runs, aggregate table and plot.'+'\n'+r'\item \path{project1_toy/learned_frequency_boundary_20261009/}: learned-frequency recovery, all original failures and convergence diagnostics.'+'\n'+r'\item \path{project1_toy/visual_learned_boundaries_20261009/}: three learned-code visual predictions, fresh test data and independent verification.')
p.write_text(s,encoding='utf8')
manifest=json.loads((paper/'SOURCE_SHA256.json').read_text())
for path in [O/'results.json',O/'independent_verification.json',O/'crossing_transfer.png',H/'PROTOCOL.md']:
 manifest.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
(paper/'SOURCE_SHA256.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
with (paper/'README.md').open('a',encoding='utf8') as f:f.write('\n\n## Added controlled visual test\n\nThe manuscript now includes learned-frequency recovery and prospective transfer of three p=.2 learned-code crossings through four new CNNs. All three ideal-root errors pass the registered .025 tolerance; ordering survives paired background bootstrap. Two ideal roots fall outside fine observed brackets, explicitly reported. New background IDs; one CNN initialization, imposed targets and code noise only. See visual_learned_boundaries_20261009/README.md for exact numbers and provenance.\n')
print('Results, interpretation, derivation source and manuscript updated.')
