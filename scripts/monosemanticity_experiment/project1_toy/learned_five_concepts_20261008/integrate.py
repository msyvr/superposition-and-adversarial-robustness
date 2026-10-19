import json,shutil
from pathlib import Path
here=Path(__file__).parent; work=here.parents[1]; out=here/'run_v1'
r=json.loads((out/'results.json').read_text()); v=json.loads((out/'independent_verification.json').read_text())
assert v['all_saved_risks_verified']
rows=[]
for a,b in zip(r['records'],v['checks']):
 roots=', '.join(f'{t:.6g}' for t in b['numerical_roots']) or ('Near-zero unresolved' if b['unresolved_zero_brackets'] else 'None on grid')
 rows.append(f"{a['p']:.2f} & {a['seed']} & {a['clean_detection_gap']:+.6f} & {roots} & {'Pass' if b['loss_stability'] else 'Fail'}\\\\")
section=r'''
% BEGIN LEARNED FIVE CONCEPTS
\section{Five concepts in two dimensions: the learned-load check}
\paragraph{Fixed question and assumptions.}
Does the lecture's sharing-minus-mono concept-detection comparison show a
clean advantage followed by reversal when five directions are learned in two
dimensions? Keep independent Bernoulli($p$) concepts, equal importance,
$\|W\|_F^2=2$, the same midpoint detectors, and Gaussian code noise.
Use $p=.10,.20,.35,.50,.70$ and seeds $0,1,2$. An odd number cannot all be
partitioned into two pairs, but the encoder can sacrifice a concept; this
possibility must be checked rather than assuming a new mechanism.

\paragraph{Training and risk calculation.}
Train the exact 32-state tied-ReLU reconstruction objective
\[
 L(W,\beta)=\sum_{b\in\{0,1\}^5}P_p(b)
 \sum_{i=1}^5\bigl[b_i-\operatorname{ReLU}((W^\top Wb)_i+\beta_i)\bigr]^2
\]
for 5,000 projected-Adam steps, learning rate $.01$, coefficients $.9,.999$,
epsilon $10^{-8}$. Retain all final encoders, biases, traces and checkpoints.
Reconstruction selects geometry; the fixed detection rule does not use its biases.
With $G=W^\top W$, $h=Wb+\xi$, $\xi\sim N(0,\sigma^2 I_2)$,
predict $\widehat b_i=\mathbf1\{w_i^\top h>G_{ii}/2\}$. Conditional on $b$,
$w_i^\top h$ is normal with mean $(Gb)_i$ and variance $\sigma^2G_{ii}$.
Therefore presence errors are the lower Gaussian tail at the threshold,
and absence errors are the upper tail. Adding these marginal error probabilities
over concepts and states, without assuming detector-output independence, gives
\[
 R_W=\sum_bP_p(b)\sum_{i:G_{ii}>0}
 \Phi\!\left(-\frac{(2b_i-1)((Gb)_i-G_{ii}/2)}{\sigma\sqrt{G_{ii}}}\right)
 +\sum_{i:G_{ii}=0}p.
\]
At $\sigma=0$ evaluate strict decisions directly. Small positive columns are
not replaced by zero using a chosen cutoff.
Mono stores two unit orthogonal columns and omits three concepts:
\[
 R_m=2\Phi(-1/(2\sigma))+3p.
\]
The fixed control has two orthogonal antipodal pairs, columns of norm
$1/\sqrt2$, and an omitted fifth concept. Its risk is $2R_{\rm pair}+p$.
Thus its difference from mono equals the four-concept control's difference;
this cancellation is a control identity, not a new load law.

\paragraph{All outcomes, including training failures.}
Evaluate $\sigma=0,.01,\ldots,1.50$. Refine roots only within detected sign brackets.
The table lists clean summed detection-risk gaps, numerical roots and the
unchanged last-two-window loss-stability diagnostic (tolerance $10^{-5}$).
\begin{center}\small
\begin{tabular}{rrrrl}\toprule
$p$ & Seed & Clean gap & Detected noise roots & Loss stability\\\midrule
'''+'\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{center}
Only the three $p=.10$ runs pass loss stability. Those runs have four substantial
columns and one very small column, consistent with sacrificing a concept.
Their refined crossings occur at $3.15\,10^{-7},5.47\,10^{-7},6.72\,10^{-5}$. Tiny columns make these brackets
highly sensitive to vanishing feature strength; do not present them as a robust
non-pair storage boundary. At $p=.20$, seeds 0 and 1 have clean advantages and
finite-noise crossings, but both fail loss stability. Seed 1 retains five
nonzero columns, with a third column overlapping an antipodal pair, yet this
final iterate does not establish converged storage selection.
All other runs fail the same diagnostic. No globally optimal geometry,
complete root count or continuous phase boundary is certified.

\begin{figure}[htbp]\centering
\includegraphics[width=\textwidth]{figures/learned_five_concept_boundary_20261008.png}
\caption{Five-concept summed detection error minus mono error. Each panel fixes
frequency $p$; horizontal axes vary Gaussian code-noise standard deviation.
Negative favors sharing, positive favors mono. Every seed is retained.
Dashed lines show two fixed pairs plus an omitted concept. Most trained
encoders fail loss stability; near-zero crossings arise from almost sacrificed columns. Connecting grid values does not establish a smooth
frequency--noise phase contour.}
\end{figure}

\paragraph{Verification, relevance and stopping decision.}
Independent state-loop recomputation checks all 2,265 learned-encoder risks
and both control formulas. Three fresh 200,000-draw simulations at $p=.20$,
seed 0, $\sigma=0,.30,.60$ pass the registered six-standard-error check.
This verifies calculation, not convergence or novelty.
For $p>.5$, the omitted-concept absence rule is worse than the best constant
prior decision; the comparator is the lecture convention, not Bayes optimality.
The completed run does not supply a reliable learned five-concept phase diagram.
It identifies a specific blocker: training geometry must be demonstrably settled
before its boundaries can support claims about learned storage.
Stop the registered experiment without extra seeds, steps or settings.
Retain all raw outcomes in
\texttt{project1\_toy/learned\_five\_concepts\_20261008/}.
% END LEARNED FIVE CONCEPTS
'''
source=work/'research_notes/volume2.tex'; s=source.read_text(encoding='utf-8')
assert '% BEGIN LEARNED FIVE CONCEPTS' not in s
needle='\\chapter{Project 2: the correct meaning of the covariance recursion}'
assert needle in s
shutil.copyfile(out/'learned_boundary.png',work/'research_notes/figures/learned_five_concept_boundary_20261008.png')
source.write_text(s.replace(needle,section+'\n'+needle),encoding='utf-8')
with (work/'project1_toy/plan.md').open('a',encoding='utf-8') as f:
 f.write('\n\n## 2026-10-08: five concepts/two dimensions, registered load check\n\nSame lecture detection risk and energy2; 15 trainings, all retained. Only p=.10 seeds pass loss stability and these sacrifice one concept; near-zero roots range from 3.15e-7 to 6.72e-5, associated with tiny columns. p=.20 has numerical finite crossings in two unstable final encoders, not a reliable learned boundary. Independent full risk and simulation verification completed. No real-model or publication novelty claim. Stop the registered test; the blocker is reliable geometry selection, not risk computation. Full setup and derivations added to Section8.43.\n')
print('Integrated Section8.43')
