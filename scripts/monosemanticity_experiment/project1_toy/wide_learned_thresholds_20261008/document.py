from pathlib import Path
import json,shutil
H=Path(__file__).resolve().parent;R=H.parents[1];O=H/'run_v1'
d=json.loads((O/'results.json').read_text());v=json.loads((O/'independent_verification.json').read_text());assert v['status']=='verified'
rows=d['runs'];maxgap=max(r['maximum_exact_frozen_gap'] for r in rows)
table='\n'.join(f"|{r['m']}|{r['seed']}|{r['risk']:.15f}|{r['max_abs_offdiagonal']:.3g}|{r['maximum_exact_frozen_gap']:.3g}|{r['numerically_coincident']}|" for r in rows)
(H/'README.md').write_text('''# Jointly learned directions and thresholds: sufficient-width control

## Motivation and pre-run prediction

The preceding fixed-midpoint experiment selected weak negative overlap. This registered test lets thresholds learn too, to distinguish useful coding from compensation for a restricted decoder. All other settings are unchanged: five independent binary concepts,p=.2,training code noise .1,total energy2,equal column norm sqrt(.4),tied unit heads,m5/m6,and the same three random initial directions per width. This is a linear toy encoder; no CNN is trained here.

Before running, PROTOCOL.md predicted the orthogonal code with prior-aware thresholds is globally best within this family. The proof conditions on independent interference and averages scalar detection risks; it is a standard noisy-detection argument specialized to our assumptions, not a claim of a new general theorem.

## All six outcomes

Analytic threshold .3381470044597721 (read exact stored value in results.json). Analytic total risk .0030667763354141065. Joint training reaches this bound within4e-14. All runs have rank5,energy2,zero clean error and successful local-gradient checks. Maximum remaining pair overlap is7.071e-7. Contrast: previous fixed-threshold learning selected overlap about-.02177,risk.003486295766797; fixed orthogonal midpoint risk.003913505645006.

|m|Seed|Training risk|Max overlap|Max frozen evaluation gap|Strict1e-8 grid coincidence|
|---|---|---:|---:|---:|---|
'''+table+f'''

The strict whole-grid1e-8 coincidence flag is false for all6. The largest remaining exact evaluation gap is {maxgap:.12g}; these small residuals are retained, not rounded to zero. Training gradients and threshold errors are finite. In the proved exactly orthogonal limit with the same thresholds, curves coincide identically. Tiny sign changes from numerical residuals are not a phase boundary. No rerun was introduced to erase them.

## Verification and what this means

Independent verify.py checks the analytic Bayes threshold/risk,finite-state risk at every grid point,finite-difference gradients,energy,norms,hashes,timing,and replays every saved Monte Carlo draw. Formula discrepancy {v['max_formula_discrepancy']:.3g};raw replay0. Sampling cells share draws. Different orthogonal orientations use different projections of the same sampled Gaussian, so paired Monte Carlo gaps need not be zero draw-by-draw even when expected risks match.

The earlier weak-overlap improvement does not survive decoder learning. Under independent concepts,isotropic code noise,equal column norms and tied heads,orthogonal coding plus fitted thresholds is globally optimal when m>=n. This does not invalidate the earlier fixed-code heatmaps; it limits their interpretation. It says nothing yet about learned real-image semantics,correlated concepts,input corruption,unequal allocation or arbitrary nonlinear decoders. It does not provide a new real-model crossover.

## Reproduce and stop

run.py archives training and evaluation in a fresh run_v1 and refuses to overwrite it. Copy run.py,verify.py,PROTOCOL.md into a fresh folder for replication using run_with_workspace_storage.ps1 and the existing Torch/SciPy runtime. Outputs include all initial/final dictionaries,thresholds,training traces,statuses,frozen hashes,31 raw draw files and exact/Monte Carlo grids. No downloads. Figures: training_and_risk.png and learned_overlap.png. Full proof and complete code are appended to both editable research-note sources and PDFs. Stop after this bounded control; no extra settings or seeds were run.
''')
(H/'TEACHER_REVIEW.md').write_text('''# Review of completeness and Project 1 interpretation

The proof uses the specific independence of b_i from other concepts. The noisy scalar score is a*b_i+Z_i+N_i; Z_i is independent nuisance, and N_i has the same Gaussian variance as orthogonal scoring. Conditioning on Z_i turns any threshold risk into an average of orthogonal scalar risks, so the globally minimal scalar risk bounds it below. The Gaussian derivative establishes a unique finite minimizer. Positive Bernoulli variances ensure Z_i is nonconstant whenever an offdiagonal entry is nonzero; uniqueness then gives strict inferiority under an optimal fixed threshold. Orthogonal dictionaries are feasible only when m>=n. Summing per-concept minima is valid for expected error counts regardless of dependencies between noise projections.

Training itself is local optimisation. Global optimality comes from the conditional-risk proof, not the six starts. Six runs independently approach the proved bound. They fail the registered1e-8 whole-grid coincidence tolerance; residual exact risk differences are explicitly kept. No threshold re-fitting is performed during evaluation. No real model,monosemantic-neuron identification or novelty certification is established.

This control resolves the specific decoder-confounding question. The main scarce-width tradeoff remains logically distinct: n>m cannot realize orthogonality for all nonzero columns. The sufficient-width result supplies a boundary condition for that question, not a reason to invent a crossover where training removes it. Stop; further experiments need a separately justified paper-critical question.
''')
section=r'''
% BEGIN LEARNED THRESHOLDS 20261008
\section{Learning the decoder removes the sufficient-width overlap advantage}
\paragraph{Registered question.}
The preceding experiment kept detection thresholds fixed while learning
directions. Now let those five thresholds learn too, keeping the same
concept distribution, energy, head restriction, noise and initial directions.
This tests whether overlap was compensating for the midpoint rule.
It is still a linear toy encoder, not a freely trained image network.

\subsection{Objective and analytic orthogonal optimum}
Let $n=5$, $m\in\{5,6\}$, $b_i$ be independent Bernoulli$(p)$,
$a=\sqrt{2/5}$ and $W=aV$, with unit columns $v_i$.
The code is $h=aVb+\xi$, $\xi\sim N(0,\sigma^2I_m)$.
Heads remain $v_i$ but thresholds $t_i\in\mathbb R$ are free.
For $C=V^\top V$, the exact risk is
\[
 R(C,t;p,\sigma)=\sum_{b\in\{0,1\}^5}p^{|b|}(1-p)^{5-|b|}
 \sum_{i=1}^5\Phi\left(-\frac{(2b_i-1)(a(Cb)_i-t_i)}{\sigma}\right).
\]
For orthogonal coding, the scalar score is $ab_i+N_i$ with
$N_i\sim N(0,\sigma^2)$. Its error at threshold $t$ is
\[
 f(t)=p\Phi((t-a)/\sigma)+(1-p)\Phi(-t/\sigma).
\]
Differentiation gives
\[
 f'(t)=\frac1\sigma\left[p\phi((t-a)/\sigma)
 -(1-p)\phi(t/\sigma)\right].
\]
The density ratio is
$\phi((t-a)/\sigma)/\phi(t/\sigma)
=\exp((2at-a^2)/(2\sigma^2))$, strictly increasing in $t$.
For $0<p<1$, the derivative changes from negative to positive exactly at
\[
 t_*=\frac a2+\frac{\sigma^2}{a}\log\frac{1-p}{p}.
\]
Thus $t_*$ is the unique global minimizer of $f$ and the orthogonal
total risk is $R_*=5f(t_*)$. The midpoint rule is optimal only for
$p=1/2$ under this scalar model.

\subsection{A global comparison within the declared family}
For any candidate unit-column dictionary, its $i$th scalar score is
\[
 v_i^\top h=ab_i+Z_i+N_i,
 \qquad Z_i=a\sum_{j\ne i}C_{ij}b_j.
\]
Independence of concepts implies $Z_i$ is independent of $b_i$;
Gaussian code noise is independent of both. Conditional on $Z_i=z$,
the detector at threshold $t_i$ has risk $f(t_i-z)$.
Therefore, for every dictionary and every threshold,
\[
 R_i=\mathbb E_{Z_i}[f(t_i-Z_i)]\ge f(t_*),
 \qquad R(C,t;p,\sigma)\ge5f(t_*).
\]
No independence between different heads' noises is needed when summing
their expected errors. Orthogonal coding achieves equality with
$t_i=t_*$, and is feasible in both tested widths.

For completeness, equality forces $t_i-Z_i=t_*$ almost surely because
$f$ has a unique minimum. But
\[
 \operatorname{Var}(Z_i)=a^2p(1-p)\sum_{j\ne i}C_{ij}^2.
\]
For $0<p<1$ this variance is positive whenever that row has a nonzero
off-diagonal entry, preventing equality. Hence every nonorthogonal
dictionary has strictly greater risk with any fixed scalar thresholds,
under these assumptions. Every optimal Gram matrix is $I_5$ and every
optimal threshold is $t_*$. Encoder orientation remains arbitrary.
This is a standard conditional-detection argument specialized to our
family, not a novelty claim or a theorem about arbitrary neural networks.
It does not apply unchanged to correlated concepts, input noise,
unequal concept norms or different heads. Orthogonality for all concepts
is unavailable at $m<n$, so this does not settle the scarce-width tradeoff.

\subsection{Training protocol and all outcomes}
Jointly optimize normalized direction parameters and unconstrained
thresholds at $p=0.2$, $\sigma=0.1$. Initial thresholds are $a/2$;
directions use exactly seeds 20261050--20261052 in each width.
L-BFGS-B uses float64 derivatives, maximum 1000 iterations,
function tolerance $10^{-13}$, gradient tolerance $10^{-9}$ and
maximum 50 line-search steps. A separate orthogonal baseline learns
its thresholds numerically and is checked against the analytic solution.
All six final iterates, including statuses and traces, are retained.

The analytic threshold is approximately $0.33814700446$, and the
global total-risk bound is approximately $0.003066776335414$.
All six joint runs reach it within $4\times10^{-14}$, have rank five,
energy two, zero clean error, and pass the registered local-gradient checks.
Their largest off-diagonal overlap is below $7.1\times10^{-7}$.
Thus the earlier overlap near $-0.02177$ disappears when thresholds
learn. Its fixed-head risk was $0.003486295766797$; the orthogonal
midpoint reference had risk $0.003913505645006$.
Global optimality is supplied by the proof, not by the number of random starts.

\subsection{Frozen evaluation and numerical limitations}
After saving hashes and thresholds, evaluate the same 31 frequencies
and 60 positive noise levels as before, with 10,000 saved draws per
frequency. Thresholds remain frozen at their training values; neither
model is retuned to test frequency or noise.
The exact orthogonal limit gives identical curves for both models.
Numerical iterates have small remaining overlaps and threshold errors,
so their exact curves are not identically zero in difference.
All six \emph{fail} the registered $10^{-8}$ whole-grid coincidence
tolerance; the largest gap is MAXGAP.
This is retained rather than rounded away. It is not evidence of a
meaningful phase boundary: the proof identifies the exact shared optimum,
and the finite optimiser leaves residual parameter differences.
There was no restart or extra run to erase these residuals.
Paired Monte Carlo differences can be nonzero even for orthogonal
dictionaries, since different orientations project the same sampled
noise differently; their Gaussian marginal laws remain the same.

\begin{figure}[htbp]\centering
\includegraphics[width=0.98\textwidth]{FIGPATH/training_and_risk.png}
\caption{Left: all six joint-training risk traces approach the analytic
global bound. Right: frozen exact risk differences at evaluation $p=0.2$.
The small residual scale reflects finite optimiser accuracy; these are
not claimed as a mono-versus-overlap phase boundary.}
\end{figure}
\begin{figure}[htbp]\centering
\includegraphics[width=0.85\textwidth]{FIGPATH/learned_overlap.png}
\caption{Final Gram matrices minus $I_5$, shown on the fixed
$\pm0.025$ scale comparable to the previous overlap magnitude.
Every run is nearly orthogonal; the maximum remaining overlap is
below $7.1\times10^{-7}$.}
\end{figure}

An independent program checks scalar optimal thresholds and risk,
finite-state enumeration at every cell, finite-difference gradients,
matrix hashes, timing, energy, norms and all raw simulation scores.
All saved simulations replay exactly, and formula differences are below
$10^{-12}$. Shared draws across cells do not provide simultaneous
confidence intervals. This control resolves a decoder restriction in
the sufficient-width toy study; it does not establish real-image transfer
or a new conference contribution on its own. The registered six-run
experiment stops here.

\subsection{Complete executable programs}
Use a fresh folder containing the protocol to reproduce these programs;
the runner refuses to overwrite its archived output. All thresholds,
dictionaries and raw draws are saved. The verifier does not import the runner.
\subsubsection*{Training and frozen evaluation}
\begin{lstlisting}[language=Python]
RUN_CODE
\end{lstlisting}
\subsubsection*{Independent verification}
\begin{lstlisting}[language=Python]
VERIFY_CODE
\end{lstlisting}
% END LEARNED THRESHOLDS 20261008
'''
section=section.replace('MAXGAP',f'${maxgap/1e-7:.4f}\\times10^{{-7}}$').replace('RUN_CODE',(H/'run.py').read_text()).replace('VERIFY_CODE',(H/'verify.py').read_text())
for path,marker,figpath in [(R/'research_notes/volume2.tex',r'\section{Reproduction programs for the five-concept and visual experiments}','../project1_toy/wide_learned_thresholds_20261008/run_v1'),(R/'output/overleaf/monosemanticity_notes/main.tex',r'\section{Complete reproduction programs}','figures/free_thresholds')]:
 text=path.read_text(encoding='utf-8');assert 'BEGIN LEARNED THRESHOLDS' not in text and marker in text
 path.write_text(text.replace(marker,section.replace('FIGPATH',figpath)+'\n'+marker,1),encoding='utf-8')
dest=R/'output/overleaf/monosemanticity_notes/figures/free_thresholds';dest.mkdir(exist_ok=True)
for name in ['training_and_risk.png','learned_overlap.png']:shutil.copyfile(O/name,dest/name)
print('Complete proof, outcomes and reproduction code integrated.')

