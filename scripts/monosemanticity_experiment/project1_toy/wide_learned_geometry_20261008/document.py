from pathlib import Path
import json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent; R=H.parents[1];O=H/'run_v1'
rows=json.loads((O/'results.json').read_text());ver=json.loads((O/'independent_verification.json').read_text());assert ver['status']=='verified'
g=np.load(O/'grids.npz');fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
for q,row in enumerate(rows):ax.plot(g['sigma'],g['theory'][q,:,6],label=f"m={row['m']}, seed {row['seed']}",alpha=.7)
ax.axhline(0,color='gray');ax.axvline(rows[0]['roots_p02'][0],color='black',ls='--',label='First numerical equality')
ax.set(xlim=(0,.3),xlabel='Evaluation code noise sigma',ylabel='Learned minus orthogonal expected errors',title='Frozen learned geometry, evaluation p=0.2');ax.legend(fontsize=7);fig.savefig(O/'learned_slice.png',dpi=180)
table='\n'.join(f"|{r['m']}|{r['seed']}|{r['final_training_risk']:.12f}|{r['clean_risk']:.1f}|{r['rank']}|{r['roots_p02'][0]:.9f}|" for r in rows)
(H/'README.md').write_text('''# Training selects concept directions at sufficient width

Read PROTOCOL.md, then run_v1/results.json and independent_verification.json. This is the bounded follow-up to the prescribed n5,m5/m6 dictionaries. Training here receives known binary concepts and directly learns linear encoder directions: it does not train a CNN from images.

## What was held fixed and what was learned

Five independent Bernoulli(.2) concepts, total encoder energy2, each column norm sqrt(.4), tied unit-direction heads, fixed midpoint threshold sqrt(.4)/2, Gaussian code noise .1 in training. Directions alone are learned. No orthogonality penalty or target dictionary. Six local optimisations from three predetermined independent starts at each m. Frozen matrices precede evaluation. This is noise-aware training at one setting, not clean-only training or retraining at every heatmap cell.

## Results, all final iterates

|m|Seed|Training detection risk|Clean risk|Rank|Evaluation crossing at p=.2|
|---|---|---:|---:|---:|---:|
'''+table+'''

Orthogonal reference training risk .00391350564500637; all six learned risks about .003486295766797, a 10.9163% relative decrease (absolute .000427209878). All final normalized Gram offdiagonals are approximately -.0217717. These are weakly overlapping full-rank directions, not dimension-forced superposition. All six local stationarity checks pass. Same Gram and risks across m5/m6 reflect rotational freedom and available dimension, not six statistically independent datasets or a global optimality proof.

At p=.2 the positive-noise equality is about .07153276. Both codes have zero clean error. The orthogonal code is better at small positive noise; learned coding is better above the equality in the tested range. Thus there is a boundary, but not a strictly better learned clean model: this is a noise-aware tradeoff under specified heads.

## Verification and interpretation

verify.py independently enumerates the risk, replays all saved raw Monte Carlo draws, checks hashes and prediction timing, energy, rank and finite-difference gradients. Results are in run_v1/independent_verification.json. A symmetric Gram family provides an exact explanation: with p<.5, fixed midpoint heads and positive noise, the derivative of risk with respect to common overlap at orthogonality is positive, so slight negative overlap improves risk. This is a feature-frequency/decoder effect; no superiority over a trained or Bayes-optimal decoder is established. All-concept orthogonal representation remains feasible. Neuron monosemanticity is basis dependent; unit Gram overlap is the measured geometry here.

## Figures and reproduction

learned_heatmaps.png: simulated error gap, p horizontally, evaluation sigma vertically, black exact finite-state equality. Color limits +/- .05 saturate stronger gaps. Geometry was trained once at p=.2,sigma=.1. learned_slice.png is a zoom of the existing exact curve at p=.2. learned_grams.png includes diagonal1; the small negative offdiagonals are easier to see numerically than on this scale.

run.py saves matrices, optimiser statuses, traces and raw bits/noise in a new run_v1, refusing to overwrite existing data. To rerun, copy scripts and protocol to a fresh folder and use run_with_workspace_storage.ps1 with the existing Torch/SciPy runtime. verify.py does not import run.py. Full code and derivations are integrated into the research notes and derivation companion. Stop after the six registered runs: no seed hunting, extra widths or real-image claim.
''')
(H/'TEACHER_REVIEW.md').write_text('''# Proof, interpretation and relevance review

The exact risk follows by projecting isotropic Gaussian code noise onto a unit head; each projection has variance sigma squared. Sum of marginal errors does not require independent heads. Independent Bernoulli states justify finite-state probabilities. The symmetric reduction conditions on the other four active concepts. Differentiation is valid for sigma>0 since this is a finite sum of smooth Gaussian tails. Positive derivative at c0,p<.5 proves a feasible small negative overlap beats orthogonality under these fixed heads; it does not prove the numerical full-geometry solution globally optimal. Gram eigenvalues 1-c (multiplicity4) and 1+4c ensure feasibility for c near0 at m>=5.

Six local numerical results and an independent finite-difference check support convergence to the same weakly negative Gram. Random starts are optimiser replication, not independent data inference. Monte Carlo validates frozen-code predictions; it is not a new transfer experiment. The paper-relevant finding is that sufficient width does not force orthogonality under fixed midpoint, noise-aware detection training. It is not spontaneous semantic discovery or universal polysemantic advantage. Clean risks tie at zero, so do not describe the result as a clean sharing advantage reversed by corruption.

The requested toy question is answered within its declared constraints. The remaining real-model question is whether freely trained image representations select comparable geometry with an honestly specified decoder. This run does not resolve that gap. Stop here rather than add settings to manufacture it.
''')
section=r'''
% BEGIN FREE WIDE GEOMETRY 20261008
\section{Training chooses geometry when every concept can fit}
\paragraph{Scope and question.}
Instead of prescribing a dictionary, learn its directions with $n=5$ and
$m\in\{5,6\}$. This is a freely selected \emph{linear toy dictionary},
not a CNN discovering concepts from pixels. Column norms, total energy,
heads, thresholds and the training distribution remain fixed. Therefore
``free geometry'' does not mean every architectural or decoder choice is free.

\subsection{Training objective and exact evaluation risk}
Let $b_i$ be independent Bernoulli$(p)$ variables and $a=\sqrt{2/5}$.
Write $W=aV$, with unit columns $v_i\in\mathbb R^m$ and $C=V^\top V$.
Thus $\|W\|_F^2=5a^2=2$. For $h=aVb+\xi$,
$\xi\sim N(0,\sigma^2I_m)$, detect $b_i=1$ precisely when
$v_i^\top h>a/2$. The signed margin for state $b$ is
\[
 d_i(b)=a(2b_i-1)\bigl((Cb)_i-1/2\bigr).
\]
Since $v_i$ is unit length, $v_i^\top\xi\sim N(0,\sigma^2)$.
Consequently the exact expected number of concept errors is
\[
 R(C;p,\sigma)=\sum_{b\in\{0,1\}^5}
 p^{|b|}(1-p)^{5-|b|}\sum_{i=1}^5
 \Phi\bigl(-d_i(b)/\sigma\bigr),\qquad \sigma>0.
\]
This sums marginal error probabilities; projected noises need not be independent.
At zero noise the strict detector is evaluated directly. For orthogonal
$C=I$, every signed margin is $a/2$, so
$R(I;p,\sigma)=5\Phi(-a/(2\sigma))$, independent of $p$.

Training minimizes $R(C;0.2,0.1)$ over directions, with no target Gram
matrix or orthogonality penalty. Gaussian random starts are normalized by
column. Float64 automatic derivatives feed L-BFGS-B with maximum 1000
iterations, function tolerance $10^{-13}$, gradient tolerance $10^{-9}$
and maximum 50 line-search steps. Seeds 20261050--20261052 are retained
at each width. Raw parameters are normalized inside the objective.
This is noise-aware training at one fixed condition; matrices are frozen
before evaluation and are not trained separately at each heatmap cell.

\subsection{Why weak negative overlap is selected}
The six outcomes have nearly constant negative off-diagonals. To explain
that observation, consider the feasible symmetric family
\[
 C(c)=(1-c)I_5+c\mathbf1\mathbf1^\top.
\]
Its eigenvalues are $1-c$ with multiplicity four and $1+4c$ once;
it is positive semidefinite for $-1/4\le c\le1$ and positive definite
in the interior. Thus nearby negative $c$ is realizable in both tested widths.
Conditional on concept $i$, let $K$ be the number of other active concepts.
Independence gives $K\sim\operatorname{Binomial}(4,p)$ in either condition.
When $b_i=1$ the signed margin is $a(1/2+cK)$; when $b_i=0$
it is $a(1/2-cK)$. Hence, exactly,
\[
 R(c;p,\sigma)=5\sum_{k=0}^4\binom4k p^k(1-p)^{4-k}
 \left[p\Phi\!\left(-\frac{a(1/2+ck)}{\sigma}\right)
 +(1-p)\Phi\!\left(-\frac{a(1/2-ck)}{\sigma}\right)\right].
\]
With $\phi$ the standard Gaussian density, differentiating this finite sum gives
\[
 \frac{\partial R}{\partial c}=\frac{5a}{\sigma}
 \sum_{k=0}^4\binom4k p^k(1-p)^{4-k}k
 \left[(1-p)\phi\!\left(\frac{a(1/2-ck)}{\sigma}\right)
 -p\phi\!\left(\frac{a(1/2+ck)}{\sigma}\right)\right].
\]
At orthogonality, using $\mathbb E K=4p$,
\[
 \left.\frac{\partial R}{\partial c}\right|_{c=0}
 =\frac{20ap(1-2p)}{\sigma}\phi\!\left(\frac a{2\sigma}\right).
\]
For $0<p<1/2$ and $\sigma>0$, this is positive. Smoothness and
feasibility imply some sufficiently small negative $c$ has lower risk
than $c=0$. This is a proved statement \emph{under these fixed midpoint
heads}. More frequent absences benefit from negative overlap, at a cost
to less frequent presences. It is not a universal statement that overlap
beats monosemanticity, nor a comparison with an optimal decoder.
At $p=1/2$ the derivative vanishes; no conclusion about selection follows
from this first derivative alone. At $\sigma=0$ this differentiation is inapplicable.

\subsection{Numerical training outcomes and boundary}
All six optimisations satisfy the registered tangent-gradient check and
return rank-five dictionaries of energy two. Their normalized pairwise
overlaps are approximately $-0.0217717$. Every clean state is detected
correctly. Training risk is approximately $0.003486295766797$,
versus $0.003913505645006$ for orthogonal coding: an absolute decrease
of $0.000427209878$ or approximately $10.916\%$ relative.
The one-dimensional symmetric derivative has a numerical stationary
point near $c=-0.0217717$, agreeing with the unconstrained directional runs.
Neither this scalar calculation nor six starts certifies a global optimum.
Widths five and six reach essentially the same Gram matrix: orientations
may differ. Full rank five is not dimension-forced superposition, and
individual-neuron monosemanticity can change under rotation.

Frozen-code evaluation at $p=0.2$ has a positive-noise equality near
$\sigma=0.07153276$. Both codes have zero clean error. Orthogonal coding
wins at small positive noise; the learned code wins above this equality
over the tested interval. This does \emph{not} demonstrate a strict clean
sharing advantage that later reverses. It demonstrates a noise-aware
geometry tradeoff when width permits all concepts to be stored.

\begin{figure}[htbp]\centering
\includegraphics[width=0.98\textwidth]{FIGPATH/learned_heatmaps.png}
\caption{Six frozen learned dictionaries. Horizontal axis: evaluation
activation probability; vertical axis: Gaussian code-noise standard deviation.
Colour is simulated learned-minus-orthogonal expected error, with saturation
at $\pm0.05$. Black curves are equality contours of the exact finite-state
risk, not fits. Blue favours learned coding. Training was only at $(0.2,0.1)$.}
\end{figure}
\begin{figure}[htbp]\centering
\includegraphics[width=0.8\textwidth]{FIGPATH/learned_slice.png}
\caption{Exact risk-gap curves at evaluation $p=0.2$, zoomed to the
low-noise range. The six curves nearly coincide. The vertical line marks
the numerical positive-noise equality; zero-noise risks tie.}
\end{figure}

\subsection{Independent verification and stopping decision}
Evaluation uses 10,000 saved Bernoulli states and Gaussian noise draws per
frequency, over 31 frequencies and 60 positive noise levels. A separate
program checks matrix hashes, evaluation timing, energy, rank, independent
finite-state enumeration, finite-difference gradients and every raw
Monte Carlo result. Formula discrepancies are below $10^{-12}$ and raw
replay discrepancies are zero. Samples are shared across cells: pointwise
standard errors are not simultaneous confidence intervals. Six starts
are optimisation replication, not six independent datasets.
The bounded toy question is answered within its declared constraints.
No freely trained CNN, natural semantics, optimal-decoder comparison or
research-novelty certification follows. No additional widths or seeds
were introduced to improve the result.

\subsection{Complete executable programs}
The training program below refuses to overwrite its archived output
folder. Copy it and its protocol to a fresh folder for a rerun. It saves
initial/final matrices, traces, gradients, hashes and raw evaluation draws.
The independent verifier does not import the runner.
\subsubsection*{Training and frozen-code evaluation}
\begin{lstlisting}[language=Python]
RUN_CODE
\end{lstlisting}
\subsubsection*{Independent verification}
\begin{lstlisting}[language=Python]
VERIFY_CODE
\end{lstlisting}
% END FREE WIDE GEOMETRY 20261008
'''
section=section.replace('RUN_CODE',(H/'run.py').read_text()).replace('VERIFY_CODE',(H/'verify.py').read_text())
for path,marker,figpath in [(R/'research_notes/volume2.tex',r'\section{Reproduction programs for the five-concept and visual experiments}', '../project1_toy/wide_learned_geometry_20261008/run_v1'),(R/'output/overleaf/monosemanticity_notes/main.tex',r'\section{Complete reproduction programs}','figures/free_wide')]:
 text=path.read_text(encoding='utf-8'); assert 'BEGIN FREE WIDE GEOMETRY' not in text and marker in text
 path.write_text(text.replace(marker,section.replace('FIGPATH',figpath)+'\n'+marker,1),encoding='utf-8')
dest=R/'output/overleaf/monosemanticity_notes/figures/free_wide';dest.mkdir(exist_ok=True)
for name in ['learned_heatmaps.png','learned_slice.png','learned_grams.png']:shutil.copyfile(O/name,dest/name)
print('Documentation and editable LaTeX updated.')
