import json,shutil
from pathlib import Path
H=Path(__file__).parent;work=H.parents[1];O=H/'run_v1'
r=json.loads((O/'results.json').read_text());v=json.loads((O/'verification.json').read_text());f=json.loads((O/'fixed_pentagon_results.json').read_text())
assert v['all_14400_analytic_grid_values_verified']
section=r'''
% BEGIN DETECTION REPAIR
\section{Direct fixed-geometry extension and detection-objective repair}
\paragraph{What the original heatmap computed.}
The lecture pair figure used analytical risk for both its colours and its zero
contour. It was not a trained-encoder experiment. The same calculation applies
to any explicitly specified $n$-concept, $m$-dimensional dictionary and decoder.
Counts alone do not determine a boundary; the geometry and decoder must be stated.
The experiments below separately check fixed geometry and learned geometry.

\paragraph{General detector formula, with constants treated explicitly.}
Let $b\in\{0,1\}^n$ have independent Bernoulli($p$) entries, $h=Wb+\xi$,
$\xi\sim N(0,\sigma^2I_m)$ independently, and $\|W\|_F^2=m$.
Choose unit score directions $v_i$ and thresholds $t_i$, all frozen before
evaluation. A detector outputs $\mathbf1\{v_i^\top h>t_i\}$; alternatively
it can always output zero or one. Write $D,C_0,C_1$ for these disjoint choices.
Conditioning on $b$, the score has mean $\mu_i(b)=v_i^\top Wb$ and variance
$\sigma^2$, because $\|v_i\|=1$. Presence errors occur below $t_i$, and absence
errors above $t_i$. Thus the exact summed error is
\[
 R(p,\sigma)=\sum_bP_p(b)\sum_{i\in D}
 \Phi\!\left(-\frac{(2b_i-1)(\mu_i(b)-t_i)}{\sigma}\right)
 +|C_0|p+|C_1|(1-p).
\]
At zero noise use deterministic strict decisions. Linearity of expectation
requires no independence between different detector outputs.
For nonzero $w_i$, choosing $v_i=w_i/\|w_i\|$ and $t_i=\|w_i\|/2$
recovers the lecture's midpoint detector. Constant choices avoid imposing a
noise-dominated midpoint detector on an almost discarded concept. They do not
erase its error: that error is still $p$ or $1-p$.

\paragraph{Five-concept fixed pentagon: exactly the pictured method.}
For $i=0,\ldots,4$, let $\alpha_i=2\pi i/5$,
$v_i=(\cos\alpha_i,\sin\alpha_i)^\top$, and
$w_i=\sqrt{2/5}\,v_i$. This gives total encoder energy two. All five
midpoint detectors are retained, with $t_i=\sqrt{2/5}/2$.
For mono, store two orthogonal unit columns and predict absence for three
omitted concepts. Its risk is $2\Phi(-1/(2\sigma))+3p$.
Substituting the pentagon into the general formula gives
\[
 \mu_i(b)=\sqrt{2/5}\sum_{j=0}^4
 \cos\!\left(2\pi(i-j)/5\right)b_j,
\]
so its boundary is the zero of the explicitly evaluated 32-state risk difference.
This is an exact finite sum involving normal tails; the numerical contour is not
a global-optimum theorem or a fitted law.
At $p=.20$, clean sharing risk is $.40352$, versus mono $.60000$; the detected
noise crossing is $.17108537$. The following colours come from simulation,
not the analytical formula; black contours use only the formula.
\begin{figure}[htbp]\centering
\includegraphics[width=.85\textwidth]{figures/fixed_pentagon_heatmap_20261008.png}
\caption{Direct extension of the lecture comparison to five concepts in two
dimensions. Simulated risk difference is blue when sharing wins, red when mono
wins. Black is the analytical equality contour for the fixed regular pentagon
and stated midpoint detectors. This does not claim training chooses a pentagon.}
\end{figure}

\paragraph{Repairing the learned comparison.}
Start from all three saved $n=5,m=2,p=.20$ encoders. Train detection, rather
than reconstruction, at fixed noise $\sigma_{\rm train}=.02$. Positive noise
smooths the otherwise discontinuous zero-noise detection objective; it is a
disclosed training-condition change. Parameterise
\[
 w_i=\sqrt{2s_i}\,v_i,\quad
 s_i=\frac{e^{\ell_i}}{\sum_j e^{\ell_j}},\quad
 v_i=(\cos\alpha_i,\sin\alpha_i)^\top.
\]
Optimise angles, logits $\ell_i\in[-12,12]$ and thresholds $t_i\in[-4,4]$
with L-BFGS-B on the exact detector risk, at most 2,000 iterations, max line
search 50, function tolerance $10^{-12}$ and gradient tolerance $10^{-7}$.
This parameterisation maintains energy two and avoids division by a vanishing
column norm. Constant absence/presence are then compared with each fitted
detector using training conditions only; the lowest-risk choice is frozen.
At $p=.20$ presence costs $.8$, so only absence ($.2$) can replace a detector.
Mono's stored midpoint detectors are also compared with constants under the
same training condition, and remain detectors; its omitted concepts use absence.
No thresholds or mode choices change with test noise or evaluation frequency.

\paragraph{Numerical convergence and results.}
All three bounded local optimisations report success and projected gradient
infinity norm below $10^{-5}$ (in fact below $7.3\,10^{-8}$). They take
38, 11 and 28 iterations. This resolves the registered numerical convergence
check; it does not certify global optimality. Small-noise Gaussian detection
can have nearly flat local plateaus, so a small gradient is not proof of a
unique or especially informative learned geometry.
\begin{center}\begin{tabular}{rrrr}\toprule
Seed & Clean sharing error & Mono error & Detected crossing at $p=.20$\\\midrule
0 & .280000 & .600000 & .202698\\
1 & .320000 & .600000 & .185423\\
2 & .320000 & .600000 & .184090\\\bottomrule
\end{tabular}\end{center}
Seeds 0 and 2 choose a constant-absence output for one concept; seed 1 keeps
all five detectors. Thus not every run is a clean all-concepts-retained example.
The following heatmaps vary evaluation $p$ for encoders trained only at $.20$.
They describe frozen encoders under frequency shift, not retraining at each $p$
or a phase boundary between globally optimal learned codes.
\begin{figure}[htbp]\centering
\includegraphics[width=\textwidth]{figures/repaired_learning_heatmap_20261008.png}
\caption{Three locally converged detection-trained encoders with frozen
decoders. Colours are simulated gaps and black contours are exact conditional
risk equalities for the saved encoders. Training frequency is $.20$, training
noise $.02$ in every panel. Decoder learning distinguishes these from the
lecture's fixed midpoint comparison.}
\end{figure}

\paragraph{Independent experimental check of the original figure.}
Use the original two-concept fixed codes and thresholds, with amplitudes one
and $1/\sqrt2$ for the two controls. Independently simulated colours and the
analytical contour agree within Monte Carlo variation.
\begin{figure}[htbp]\centering
\includegraphics[width=\textwidth]{figures/original_simulation_heatmap_20261008.png}
\caption{The original lecture geometries, now with experimental colours:
binary states and Gaussian noise are drawn and errors counted directly.
The black line is calculated from the previously derived risks. The original
lecture figure instead used analytical risk for both colours and contour.}
\end{figure}

\paragraph{Settings, verification and interpretation.}
All heatmaps use 40 frequencies $.02,.04,\ldots,.80$ and 60 noise levels
$.025,.050,\ldots,1.50$. At each frequency draw 20,000 independent states
and standard-normal noise vectors with seed 20261028. Sharing and mono use
paired draws; save all raw draws and cellwise paired standard errors.
Reusing draws correlates cells; no simultaneous significance claim is made.
Independent conditional-state calculations reproduce all 14,400 analytical
values to $2.67\,10^{-15}$; 45 learned-simulation checkpoints are replayed.
For the original and learned heatmaps, 99.94\% of the 12,000 cells lie within
three cellwise standard errors, with maximum standardised discrepancy 3.53.
For the pentagon, 99.21\% do, with maximum 3.21. These checks establish
conditional risk agreement, not parameter-free prediction of learned geometry.
At high $p$, constant absence for omitted concepts remains the lecture's
convention and is not the best constant-prior comparator. All protocols,
optimiser traces, parameters, draws, risks and verification are preserved under
\texttt{project1\_toy/detection\_repair\_20261008/}.
No new publication-novelty or real-network-transfer claim follows from this run.
Stop the bounded repair and fixed-geometry experiment without searching shapes,
seeds or extra loads.
% END DETECTION REPAIR
'''
src=work/'research_notes/volume2.tex';s=src.read_text(encoding='utf-8');assert '% BEGIN DETECTION REPAIR' not in s
needle='\\chapter{Project 2: the correct meaning of the covariance recursion}';assert needle in s
for name in ['original_simulation_heatmap','fixed_pentagon_heatmap','repaired_learning_heatmap']:
 shutil.copyfile(O/(name+'.png'),work/'research_notes/figures'/(name+'_20261008.png'))
src.write_text(s.replace(needle,section+'\n'+needle),encoding='utf-8')
with (work/'project1_toy/plan.md').open('a',encoding='utf-8') as q:
 q.write('\n\n## 2026-10-08: direct fixed-geometry boundary and detection repair\n\nChecked original plotting code: colours and contour were both analytic, not an experiment. Direct n5/m2 energy2 regular-pentagon extension uses the same midpoint risk: p=.2 clean .40352 versus mono .6, numerical root .17108537. Independent simulated heatmap colours agree with exact contour. Separately repair the three saved p=.2 encoders by training detection at fixed noise .02 and fitting/fixing score thresholds and constant-output options. All pass the registered projected-gradient check, with roots .202698/.185423/.184090 and clean risks .28/.32/.32 versus .6. Local small-noise plateaus are not global optima. Two seeds use a constant output. Heatmaps sweep evaluation frequency only, not retraining. All 14400 formula values independently verified. No novelty/native-transfer claim. Full assumptions and derivations in section8.44; bounded tests complete.\n')
print('Integrated Section 8.44')
