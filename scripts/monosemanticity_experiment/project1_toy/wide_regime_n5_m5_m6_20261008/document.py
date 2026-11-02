import json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;R=H.parents[1]
fixed=json.loads((H/'fixed_run/results.json').read_text());fv=json.loads((H/'fixed_run/verification.json').read_text());assert fv['status']=='verified'
rows=[];fig,ax=plt.subplots(figsize=(7,4.5),constrained_layout=True)
for seed in [20261030,20261031,20261032]:
 o=H/f'visual_seed_{seed}/run_v1';r=json.loads((o/'result.json').read_text());v=json.loads((o/'independent_verification.json').read_text());assert v['status']=='verified'
 rows.append(dict(seed=seed,clean_gap=r['clean_gap_p02'],predicted_root=r['prediction']['calibration_roots'][0],bin=r['observed_crossing_brackets_p02'][0],max_prediction_error=r['prediction_curve_max_error'],passed=r['quantitative_transfer_passed'],formula_error=v['max_formula_discrepancy']))
 a=np.load(o/'test_results.npz');ax.plot(a['sigma'],a['simulation_gap'][:,6],label=f'Seed {seed}')
ax.axhline(0,color='gray');ax.axvline(.3857360569171105,color='black',ls='--',label='Ideal formula');ax.set(xlabel='Gaussian bottleneck noise sigma',ylabel='Overlap minus all-concept mono risk',xlim=(0,1.5),title='n=5, m=5: controlled CNN comparison');ax.legend(fontsize=8);fig.savefig(H/'visual_comparison.png',dpi=180)
(H/'SUMMARY.json').write_text(json.dumps(dict(fixed=fixed,verification=fv,visual=rows),indent=2))
table='\n'.join(f"|{r['seed']}|{r['clean_gap']:.8f}|{r['predicted_root']:.8f}|{r['bin'][0]:.3f}-{r['bin'][1]:.3f}|{r['max_prediction_error']:.8f}|{r['passed']}|" for r in rows)
(H/'README.md').write_text('''# Wide regime: five concepts, five/six available coordinates

Read PROTOCOL.md first. All storage is under this separate folder. This continues the same binary concept-detection loss, fixed midpoint heads, total target-code energy2 and Gaussian code noise. Mono stores all5 concepts; nothing is omitted. Overlap is full rank5 with normalized Gram .25I+.75C_pentagon; geometry is prescribed. m6 pads codes and heads with an unused sixth coordinate, not a learned width sweep.

## Fixed result

At p=.2, clean mono risk0; overlap .2448. Exact finite-state risk has a numerical crossing .3857360569171105. Mono wins below it, overlap above it in the evaluated range. This reverses the direction seen when scarce capacity makes mono omit concepts. High-noise overlap benefit is specific to midpoint detectors: the negative off-diagonal sum biases predictions toward absence when concepts are rare. It does not prove overlap is better with optimal/prior-aware decoding.

Orthogonal rotation gives identical exact risk; Monte Carlo curves need not be identical draw-by-draw unless noise is rotated too. m6 padding produces zero prediction disagreements. Independent enumeration difference <=1.34e-15; full saved-draw replay discrepancy0. Full-rank overlap has no clean threshold ties. 99.73% overlap grid cells within3SE, largest4.52SE; shared draws/cells correlated, not simultaneous confidence claims.

## Controlled visual result

Same marks, backgrounds, splits, training settings as earlier; five output coordinates instead of2. Three seeds fixed before training, all final iterates retained. Primary prediction criterion was maximum p=.2 empirical-minus-calibration risk-gap error <=.03, fixed before runs. This differs explicitly from the previous clean-sharing reversal gate because mono is expected to win clean here.

|Seed|Clean overlap-minus-mono gap|Calibration root|Observed bin|Max curve prediction error|Pass|
|---|---:|---:|---|---:|---|
'''+table+'''

All3 train80epochs, prospective predictions precede held-out scoring and independent raw replay passes. Ideal root lies in the first2 crossing bins, but NOT seed20261032's [.350,.375] bin; its distance to midpoint is .023236, within previous .05 crossing tolerance. Thus do not claim exact ideal agreement in all seeds. Calibration predictions are .40584,.38365,.37381; first prediction is also outside its observed bin, despite passing tolerance. No independent-data or spontaneous geometry claim.

## Threshold-tie erratum

The embedded rank2 pentagon has20 exact midpoint ties across the32states/5targets. Raw floating-point clean risk is unstable to evaluation order. Under the stated strict rule (equal means absent), mathematically tie-consistent p=.2 clean risk is .4496; the earlier .40352 and this run's raw .39328 are archived machine-tie outputs, not exact clean risks. Positive-noise formula and .17108537 original crossing are unaffected because Gaussian equality has probability0. MATH_CHECK.json records the tie-aware result separately. Original raw runs are preserved.

## Reproduction and scope

fixed.py generates a fresh fixed_run (do not overwrite archive), verify_fixed.py replays it, check_math.py checks finite-state/asymptotic calculations. prepare_visual.py creates3seed folders from the existing original visual runner; those generated run.py/verify.py files are saved and executable independently. Use the workspace storage launcher and existing torch/scipy runtime. document.py is authoring only; do not rerun against already-integrated documents. Code, raw bits/noise/images, model checkpoints, histories, prediction hashes, results and verifications are retained. No data download was necessary. The first launcher failed from missing SciPy before scientific computation; execution then used the existing research runtime.

This completes the registered comparison, not optimal storage, freely selected geometry, a full n/m law or input-corruption transfer. No novelty/main-track claim follows automatically. Stop after these settings.
''')
section=r'''
% BEGIN WIDE REGIME 20261008
\section{The sufficient-width regime: all-concept mono versus overlap}
\paragraph{Question and design.}
The scarce-width experiment compares storing more concepts with interference
against storing fewer concepts separately. Here $n=5$ and $m=5$, so the mono
baseline stores every concept. A separate $m=6$ control pads the same codes
with an unused coordinate. The loss, detector rule and total target-code
energy remain fixed. The result describes declared dictionaries, not the
geometry selected by unconstrained training.

\subsection{Dictionaries and exact risk derivation}
Let $b_i$ be independent Bernoulli$(p)$ variables, $a=\sqrt{2/5}$ and
$h=Wb+\xi$, with $\xi\sim N(0,\sigma^2I_m)$. Use $W_M=aI_5$.
Define unit pentagon directions $q_i=(\cos(2\pi i/5),\sin(2\pi i/5))$
and their Gram matrix $C_P=(q_i^\top q_j)$. The full-rank comparison is
\[
 C=\tfrac14 I_5+\tfrac34 C_P,\qquad W_O=aC^{1/2}.
\]
The positive symmetric square root fixes the realisation. Since $C_P$ is
positive semidefinite and has diagonal one, $C$ has diagonal one and
eigenvalues at least $1/4$. Thus $W_O$ has rank five, each column norm $a$,
and $\|W_O\|_F^2=5a^2=2=\|W_M\|_F^2$. Overlap is possible but not forced.
The mixing coefficient $1/4$ was fixed before running and not chosen to
obtain a crossing.

For either dictionary, unit-score direction $v_i=w_i/a$ and threshold
$t=a/2$ give $\widehat b_i=\mathbf1\{v_i^\top h>t\}$. Conditional on $b$,
the score is Gaussian with mean $a(Cb)_i$ and variance $\sigma^2$ for overlap.
Multiplication by $2b_i-1$ converts correct detection to a positive margin
$d_i(b)=a(2b_i-1)((Cb)_i-1/2)$. Therefore, for $\sigma>0$,
\[
 R_O(p,\sigma)=\sum_{b\in\{0,1\}^5}
 p^{|b|}(1-p)^{5-|b|}\sum_{i=1}^5
 \Phi\left(-\frac{d_i(b)}{\sigma}\right),\qquad
 R_M(p,\sigma)=5\Phi\left(-\frac{a}{2\sigma}\right).
\]
The mono identity follows because its correct signed margin is $a/2$
whether a concept is present or absent. No omitted-concept penalty remains.
The equality contour is evaluated from these finite sums, not fitted to
simulations. It is a task/dictionary/decoder-specific risk boundary.

\paragraph{Clean case.}
Mono recovers every binary concept perfectly. For overlap, enumerate the
32 states using the exact off-diagonal values
$\frac34\cos(2\pi/5)=3(\sqrt5-1)/16$ and
$\frac34\cos(4\pi/5)=-3(\sqrt5+1)/16$.
There are no midpoint ties. The summed numbers of wrong decisions over
states with $k=0,1,2,3,4,5$ active concepts are respectively
$0,0,10,5,10,5$. Weighting each state yields
\[
 R_O(p,0)=10p^2(1-p)^3+5p^3(1-p)^2+10p^4(1-p)+5p^5,
 \qquad R_M(p,0)=0.
\]
At $p=.2$, these are $.2448$ and zero. The counts are reproducible by the
saved enumeration code; they describe this fixed geometry, not an optimum.

\subsection{Why the high-noise ordering reverses}
The pentagon directions sum to zero, so $C_P\mathbf1=0$ and
$C\mathbf1=\frac14\mathbf1$. Consequently
$\sum_{j\ne i}C_{ij}=-3/4$. Independence gives
\begin{align*}
 \mathbb E[d_i(b)]
 &=a\left[p\left(\tfrac12+p\sum_{j\ne i}C_{ij}\right)
 +(1-p)\left(\tfrac12-p\sum_{j\ne i}C_{ij}\right)\right]\\
 &=a\left[\tfrac12-\tfrac34p(2p-1)\right].
\end{align*}
For fixed finite margins, Taylor expansion at zero gives
$\Phi(-d/\sigma)=1/2-d/(\sigma\sqrt{2\pi})+O(\sigma^{-3})$.
The finite state sum preserves this remainder order. Subtracting the mono
expansion therefore gives
\[
 R_O-R_M=
 \frac{5a(3/4)p(2p-1)}{\sigma\sqrt{2\pi}}
 +O(\sigma^{-3})\quad(\sigma\to\infty).
\]
For $0<p<1/2$, overlap is eventually better under these fixed detectors,
although it is worse on clean data. Continuity implies at least one positive
crossing; uniqueness is not proved by this expansion. Numerical evaluation
on the registered grid finds the $p=.2$ crossing $.3857360569$.
For $p>1/2$ the leading term instead favours mono. At $p=1/2$ it vanishes
and does not determine the ordering. Checks at $p=.2,.5,.8$ and
$\sigma=100,1000$ reproduce the predicted expansion and cubic remainder.
The expansion explains direction, not the finite crossing location.

\paragraph{Decoder dependence, not universal robustness.}
Negative aggregate interference shifts scores toward absence, helping rare
concepts once noise is large. The mono midpoint threshold does not use that
prior. For an isolated orthogonal concept with scores
$z\mid b_i=0\sim N(0,\sigma^2)$ and
$z\mid b_i=1\sim N(a,\sigma^2)$, posterior log odds are
\[
 \log\frac{p}{1-p}+\frac{az-a^2/2}{\sigma^2}.
\]
Hence its prior-aware Bayes threshold is
$t_{\rm Bayes}=a/2+(\sigma^2/a)\log((1-p)/p)$.
For $p<1/2$ this predicts absence as noise grows and its total risk tends
to $5p$, whereas fixed finite midpoint detectors tend to $5/2$.
Thus the high-noise overlap advantage is not an advantage over an optimal
mono decoder. This is an established Gaussian detection calculation,
included to delimit the claim, not proposed as new decoding theory.

\subsection{Rotation and unused-width controls}
For an orthogonal matrix $Q$, replace $W_M$ with $QW_M$ and the heads with
$Qv_i$. Inner products are unchanged; $Q^\top\xi$ has the same isotropic
Gaussian law. Exact risk is therefore unchanged. The same unrotated noise
draw in two simulations need not give identical errors, but their risks
agree in distribution. Separately, padding $W$ and every head with one zero
coordinate makes the sixth noise coordinate vanish from each score.
Predictions then agree pathwise for the same first five noise coordinates.
This proves the $m=6$ padding identity; it says nothing about learning to
use the extra coordinate or allocating extra energy.

\subsection{Numerical checks and heatmap}
The registered grid is $p=.05:.025:.80$, $\sigma=.025:.025:1.50$.
For each frequency, simulate 20,000 independent binary states and Gaussian
vectors, saving raw draws. Colours show independently sampled risk gaps;
black contours show analytic equality. Exact enumeration is independently
recomputed within $1.34\times10^{-15}$ and every saved simulation value
replayed with zero discrepancy. The sixth-coordinate control has zero
prediction disagreements. For full-rank overlap, 99.73\% of cells fall
within three estimated standard errors; the largest is 4.52. Cells share
draws, so this is a diagnostic rather than simultaneous confidence coverage.

\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{figures/wide_heatmap.png}
\caption{Five concepts with five available coordinates. Left: full-rank
overlap; right: rank-two pentagon embedded in the wider space. Both compare
against all-concept orthogonal storage at energy two. Red favours mono,
blue favours overlap; black is exact fixed-detector risk equality. The
rank-two panel is a geometry control, not a full-rank learned code.}
\end{figure}

\subsection{Direct visual CNN validation}
Reuse the preceding five visual marks, CIFAR backgrounds, 64/32/128
train/calibration/test groups, all 32 states per background, Adam $.005$,
batch 128 and 80 epochs. The last CNN layer now has five outputs instead
of two. The targets are $W_Mb$ and $W_Ob$; geometry remains prescribed.
The three initialisation seeds and their minibatch seeds were fixed in
advance. Noise is Gaussian at the five-dimensional bottleneck. Predict
the ideal and calibration-conditional risk curves before test scoring;
retain source/protocol/model hashes and the training-window statistic.
The primary pre-registered transfer check is a maximum $p=.2$ risk-gap
prediction error at most $.03$ over the grid. Clean-sharing advantage and
crossing existence are not prerequisites in this regime.

\begin{center}\small\begin{tabular}{rrrrl}
\hline
Seed & Clean gap & Cal. root & Observed bin & Max curve error\\\hline
'''+''.join(f"{r['seed']} & {r['clean_gap']:.5f} & {r['predicted_root']:.5f} & $[{r['bin'][0]:.3f},{r['bin'][1]:.3f}]$ & {r['max_prediction_error']:.5f}\\\\\n" for r in rows)+r'''
\hline\end{tabular}\end{center}
All three pairs complete training and pass the curve-prediction criterion.
All have mono winning clean and overlap winning at larger noise. The ideal
root is in the first two observed bins, but outside the third. Its third
seed error to the bin midpoint is $.023236$, below the prior $.05$
crossing tolerance; this is not exact bin agreement. The first calibration
root is also outside its observed bin. Independent replay is exact;
conditional-risk grids agree within $8.89\times10^{-16}$. The data and
noise are shared across seeds, so these are training-variability checks,
not independent dataset replications. No freely selected geometry or
pixel-noise transfer is established.

\begin{figure}[htbp]\centering
\includegraphics[width=.9\linewidth]{figures/wide_visual.png}
\caption{Three controlled five-output CNN pairs at $p=.2$. Positive risk
gap means mono wins. The direction reverses at higher code noise. The
dashed ideal prediction is close, but not inside every measured crossing
bin. Code geometry is supervised, and input images remain uncorrupted.}
\end{figure}

\subsection{Threshold-tie correction for the pentagon control}
The rank-two pentagon has 20 exact score/threshold ties across all states
and targets. Some zero-noise calculations previously compared floating-point
values without resolving those ties. Under the stated strict decision
rule, equality predicts absence. Its tie-consistent $p=.2$ clean risk is
$.4496$, not the archived machine-tie values $.40352$ or $.39328$.
The raw runs remain unchanged and the correction is stored separately.
Positive-noise Gaussian risk is unchanged because equality has probability
zero; the original $.17108537$ crossing is unaffected. The central full-rank
wide-regime dictionary has no threshold ties. A zero-noise deterministic
risk need not equal its right-hand limit when ties are present.

\paragraph{Review and stopping decision.}
The finite-state calculation, high-noise expansion and invariance arguments
have their assumptions and derivations above. Numerical contours are not
proofs of optimal geometry, uniqueness or a universal $n/m$ law. This
comparison is complete at the fixed settings. It adds a sufficient-width
control and exposes decoder/prior dependence, but does not automatically
establish novelty or main-track publication strength. No additional geometry
sweep is warranted by the registered task.
% END WIDE REGIME 20261008
'''
programs='\n\\subsection{Executable programs for the wide-regime comparison}\nThe generated CNN program below is seed 20261030. The other two saved programs differ only in the registered initialisation and minibatch seeds. Raw outputs are in the separate wide-regime folder. Run into fresh output folders, preserving the archived experiments.\n'
for rel in ['fixed.py','verify_fixed.py','check_math.py','visual_seed_20261030/run.py','visual_seed_20261030/verify.py']:
 programs+='\n\\paragraph{'+rel.replace('_',r'\_')+'}\n\\begin{lstlisting}[language=Python,basicstyle=\\ttfamily\\scriptsize,breaklines=true]\n'+(H/rel).read_text()+'\n\\end{lstlisting}\n'
for path,marker in [(R/'research_notes/volume2.tex',r'\section{Reproduction programs for the five-concept and visual experiments}'),(R/'output/overleaf/monosemanticity_notes/main.tex',r'\section{Complete reproduction programs}')]:
 s=path.read_text(encoding='utf-8');assert '% BEGIN WIDE REGIME 20261008' not in s and marker in s
 old='At $p=.20$, clean sharing risk is $.40352$, versus mono $.60000$; the detected'
 replacement='At $p=.20$, the archived floating-point clean sharing value is $.40352$; resolving exact midpoint ties under the strict detector gives $.4496$, versus mono $.60000$ (see the threshold-tie correction below). The detected'
 assert old in s;s=s.replace(old,replacement,1);s=s.replace(marker,section+programs+'\n'+marker,1);path.write_text(s,encoding='utf-8')
 shutil.copyfile(H/'fixed_run/wide_heatmap.png',path.parent/'figures/wide_heatmap.png');shutil.copyfile(H/'visual_comparison.png',path.parent/'figures/wide_visual.png')
with (R/'project1_toy/plan.md').open('a',encoding='utf-8') as f:
 f.write('\n\n## 2026-10-08: separate n5/m5,m6 wide-regime comparison\n\nSee wide_regime_n5_m5_m6_20261008. All-concept mono energy2 vs full-rank overlapping energy2 code. Clean p=.2 risk0 vs.2448; fixed midpoint reversal is mono-to-overlap at sigma.385736, explained by a high-noise prior/threshold effect, not superior optimal robustness. Three prescribed-geometry CNN pairs replicate reversal in [.375,.400],[.375,.400],[.350,.375]; calibration curves pass pre-registered .03 error criterion. Ideal root outside third bin, not exact agreement. Independent replay/formulas pass. m6 is unused-coordinate padding only, exact invariance verified. Pentagon zero-noise tie erratum .4496 under strict rule, raw .40352/.39328 not exact math values; positive-noise contours unchanged. Math and full code integrated into both PDFs/TeX. Stop fixed comparison; no spontaneous geometry/novelty claim.\n')
print(json.dumps(rows,indent=2))
