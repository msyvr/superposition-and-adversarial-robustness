import json,shutil
from pathlib import Path
here=Path(__file__).parent; work=here.parents[1]; out=here/'run_v1'
r=json.loads((out/'results.json').read_text()); v=json.loads((out/'independent_verification.json').read_text())
assert v['all_saved_risks_verified']
source=work/'research_notes/volume2.tex'; original=source.read_text(encoding='utf-8')
assert '% BEGIN LEARNED FOUR CONCEPTS' not in original
rows=[]
for rec,check in zip(r['records'],v['checks']):
 roots=', '.join(f'{x:.6f}' for x in check['numerical_roots']) or 'None on grid'
 rows.append(f"{rec['p']:.2f} & {rec['seed']} & {rec['clean_detection_gap']:+.6f} & {roots} & {'Pass' if check['loss_stability'] else 'Fail'}\\\\")
section=r'''
% BEGIN LEARNED FOUR CONCEPTS
\section{Learning four concept directions in two dimensions}
\paragraph{Question and fixed comparison.}
This experiment extends the lecture's concept-detection phase diagram directly:
does sharing's clean detection advantage reverse under Gaussian code corruption
when four directions are learned in two dimensions? Concepts are independent
Bernoulli($p$) variables, importance weights are all one, and encoder energy is
$\|W\|_F^2=2$. Frequencies are $.10,.20,.35,.50,.70$; seeds are $0,1,2$.
There is no real-image encoder, class-purity proxy, pixel corruption or recursive
training in this comparison.

\paragraph{Clean training and evaluation are distinct.}
Reuse the recorded projected-Adam trainer for 5,000 steps on the exact
16-state clean population objective
\[
 L(W,\beta)=\sum_{b\in\{0,1\}^4}P_p(b)
 \sum_{i=1}^4[b_i-\operatorname{ReLU}((W^\top Wb)_i+\beta_i)]^2.
\]
Use learning rate $.01$, Adam coefficients $.9,.999$, denominator epsilon
$10^{-8}$ and energy projection after every update. Retain every final iterate,
training bias, full trace and checkpoints; no best-seed or best-checkpoint selection.
Reconstruction trains geometry. Detection uses the lecture's fixed matched rule
$\widehat b_i=\mathbf1\{w_i^\top h>G_{ii}/2\}$, so the reconstruction biases
are not inserted into its thresholds. Neither global optimality of training nor
optimality of these detection thresholds is claimed.

\paragraph{Exact conditional risk of each final encoder.}
Freeze $W$ and use $h=Wb+\xi$, $\xi\sim N(0,\sigma^2 I_2)$ independently.
The earlier finite-state formula becomes
\[
 R_W(p,\sigma)=\sum_{b\in\{0,1\}^4}P_p(b)\sum_{i:G_{ii}>0}
 \Phi\!\left(-\frac{(2b_i-1)((Gb)_i-G_{ii}/2)}{\sigma\sqrt{G_{ii}}}\right)
 +\sum_{i:G_{ii}=0}p.
\]
Conditioning on $b$ makes the matched score Gaussian with mean $(Gb)_i$
and variance $\sigma^2G_{ii}$. Absence uses its upper threshold tail and
presence its lower tail; summing those marginal errors requires no independence
between detector outputs. Zero columns predict absence and cost $p$ each.
At $\sigma=0$ use the strict deterministic decisions rather than divide by zero.
This is an exact population detection formula conditional on the numerical $W$,
not a theorem that optimization selected the best possible $W$.

\paragraph{Mono and pair controls.}
Mono has $W_m=((1,0,0,0),(0,1,0,0))$, retaining two concepts and
predicting absence for the other two. Its summed detection risk is
$R_m=2\Phi(-1/(2\sigma))+2p$. The energy-two pair control has rows
$(1,-1,0,0)/\sqrt2$ and $(0,0,1,-1)/\sqrt2$.
Each row gives the lecture's equal-energy pair calculation. Linearity of
expectation therefore gives $R_{\rm pairs}=2R_{\rm pair}$ and
$R_m=2R_{\rm mono,pair}$, so their difference is twice the old difference
and has the same zero contour. This is a verification identity, not a new
load-dependent phase theorem.

\paragraph{All prescribed outcomes.}
Evaluate $\sigma=0,.01,\ldots,1.50$ and keep every point. The table shows
$R_W-R_m$ on clean data and numerical roots refined only inside detected
sign-changing grid brackets. ``None on grid'' does not certify root absence;
neither root counts nor global optimality are proved. Stability compares the
last two 100-step mean-loss windows at tolerance $10^{-5}$; a pass is not
a zero-gradient or global-optimum certificate.
\begin{center}\small
\begin{tabular}{rrrrl}\toprule
$p$ & Seed & Clean risk gap & Detected noise roots & Loss stability\\\midrule
'''+'\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{center}

\paragraph{What the learned geometry shows.}
At $p=.10,.20$, seeds 0 and 1 form approximately orthogonal antipodal
pairs with squared column norms near $1/2$. At $p=.20$, their crossings
are $.279937$ and $.279916$, close to the fixed-pair value $.279939$.
Their clean summed detection risk is $.16$, versus mono $.40$.
Seed 2 at $.20$ has zero clean advantage and fails the loss-stability diagnostic;
its different noisy crossing must not be included as a clean-advantage reversal.
There are seven stability passes and eight failures in the full set.
At higher frequencies behavior depends on the seed and includes multiple
sign changes or no detected sign change. These results establish that the
pictured mechanism can occur after learning in this model; they do not
establish a universal geometry-selection law or an arbitrary-load extension.

\begin{figure}[htbp]\centering
\includegraphics[width=\textwidth]{figures/learned_four_concept_boundary_20261008.png}
\caption{Summed four-concept detection risk minus the energy-matched mono risk.
Each panel fixes $p$; horizontal axes are Gaussian code-noise standard deviation.
Negative favors the learned encoder and positive favors mono. All three final
training seeds are shown, including unstable ones. Dashed curves are the fixed
two-pair control. Lines connect calculated grid values; different panels do not
certify a continuous contour in frequency.}
\end{figure}

\paragraph{Independent checks and limitations.}
Explicit state-loop recomputation agrees with all 2,265 learned-geometry grid
risks to at most $1.56\,10^{-15}$ and verifies both control formulas.
Fresh simulation uses 200,000 independent states and paired standard-normal
draws for $p=.20$, seed 0. At $\sigma=0,.30,.60$, calculated risks are
$.160000,.522794,1.029322$; simulated risks are $.159000,.521965,1.029425$.
All are within six empirical standard errors plus $10^{-4}$, as prescribed.
Risk is a summed number of concept errors and can exceed one.
For $p>.5$, predicting absence for an omitted concept is worse than the
best constant prior decision; retain the lecture's convention but do not call
this an optimal Bayes comparator. Learning was by reconstruction, not detection
training, and several final iterates are unstable. No novelty or native-model
transfer is claimed. Code, full settings, all histories, geometries, risks,
simulation draws and independent verification are retained under
\texttt{project1\_toy/learned\_four\_concepts\_20261008/}.
Stop this run without retries or extra settings.
% END LEARNED FOUR CONCEPTS
'''
shutil.copyfile(out/'learned_boundary.png',work/'research_notes/figures/learned_four_concept_boundary_20261008.png')
needle='\\chapter{Project 2: the correct meaning of the covariance recursion}'
source.write_text(original.replace(needle,section+'\n'+needle),encoding='utf-8')
with (work/'project1_toy/plan.md').open('a',encoding='utf-8') as f:
 f.write('\n\n## 2026-10-08: return to the lecture detection boundary, n=4/m=2\n\nRan the fixed five-frequency/three-seed learned geometry test, preserving the lecture detection risk, energy control, code noise and omitted-concept costs. At p=.20 seeds 0/1 approach antipodal pair blocks and cross at .279937/.279916, versus analytic pair .279939; seed2 has no clean advantage and is loss-unstable. Seven of 15 pass loss stability, eight fail; all retained. Three fresh simulation checks pass. Independent state-loop risks agree to 1.56e-15. This validates a learned four-concept occurrence of the pair mechanism, not an arbitrary-load law or new native-model result. PDF section8.42 and learned_four_concepts_20261008 retain every result. Stop this run without retries.\n')
print('Integrated section 8.42 and appended the research record.')
