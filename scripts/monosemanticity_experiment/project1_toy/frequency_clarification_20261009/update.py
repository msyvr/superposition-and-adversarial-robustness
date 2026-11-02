"""Clarify frequency notation without changing any archived experimental values."""
from pathlib import Path
import json, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H=Path(__file__).resolve().parent;R=H.parents[1]
H.mkdir(exist_ok=True)
task=R/'project1_toy/task_learned_visual_20261009/run_v1'
t=np.load(task/'test_results.npz');p=np.load(task/'prediction.npz')
fig,ax=plt.subplots(1,2,figsize=(13,4.8),constrained_layout=True)
im=ax[0].pcolormesh(t['p'],t['sigma'],t['simulation_gap'],cmap='RdBu_r',vmin=-1,vmax=1,shading='auto')
ax[0].contour(t['p'],t['sigma'],p['calibration_gap'],levels=[0],colors='black')
ax[0].contour(t['p'],t['sigma'],p['affine_gap'],levels=[0],colors='green',linestyles='dashed')
ax[0].set(title='Frequency shift: ONE model pair trained at p_train=0.20',xlabel='Evaluation probability p_eval (same for all 5 features)',ylabel='Test code-noise standard deviation sigma')
fig.colorbar(im,ax=ax[0],label='Shared minus mono summed detection error')
index=np.flatnonzero(np.isclose(t['p'],.2))[0]
ax[1].plot(t['sigma'],p['calibration_gap'][:,index],color='black',label='Clean-calibration prediction')
ax[1].plot(t['sigma'],p['affine_gap'][:,index],color='green',ls='--',label='Additive training-code approximation')
ax[1].scatter(t['sigma'],t['simulation_gap'][:,index],s=9,label='Held-out simulation')
ax[1].axhline(0,color='gray',lw=.7)
ax[1].set(title='One slice: p_eval = p_train = 0.20',xlabel='Test code-noise standard deviation sigma',ylabel='Shared minus mono summed detection error')
ax[1].legend(fontsize=8)
fig.savefig(H/'task_boundary_clarified.png',dpi=160);plt.close(fig)
# Archived learned toy heatmaps: these too vary evaluation, not training, p.
d=np.load(R/'project1_toy/detection_repair_20261008/run_v1/heatmap_values.npz')
fig,axes=plt.subplots(1,3,figsize=(13,4.2),constrained_layout=True)
for k,ax in enumerate(axes):
    im=ax.pcolormesh(d['p'],d['sigma'],d['simulation'][k+2],cmap='RdBu_r',vmin=-1,vmax=1,shading='auto')
    ax.contour(d['p'],d['sigma'],d['theory'][k+2],levels=[0],colors='black')
    ax.set(title=f'Toy start {k}: fixed p_train=0.20',xlabel='Evaluation probability p_eval',ylabel='Test code-noise sigma')
fig.colorbar(im,ax=axes,label='Shared minus mono error')
fig.suptitle('Frozen learned dictionaries under evaluation-frequency shift; all features share p_eval')
fig.savefig(H/'learned_toy_clarified.png',dpi=160);plt.close(fig)
# Original prescribed-coordinate CNN heatmap. Green had a different meaning!
a=np.load(R/'project1_toy/visual_detection_boundary_20261008/run_v1/test_results.npz')
c=np.load(R/'project1_toy/visual_detection_boundary_20261008/run_v1/prediction.npz')
fig,ax=plt.subplots(figsize=(7.5,5),constrained_layout=True)
im=ax.pcolormesh(a['p'],a['sigma'],a['simulation_gap'],cmap='RdBu_r',vmin=-1,vmax=1,shading='auto')
ax.contour(a['p'],a['sigma'],c['ideal_gap'],levels=[0],colors='black')
ax.contour(a['p'],a['sigma'],c['calibration_gap'],levels=[0],colors='green',linestyles='dashed')
ax.set(title='Prescribed-code CNN: fixed p_train=0.20; p_eval swept',xlabel='Evaluation probability p_eval (common to all 5 features)',ylabel='Test code-noise standard deviation sigma')
fig.colorbar(im,ax=ax,label='Shared minus mono summed detection error')
fig.savefig(H/'prescribed_visual_clarified.png',dpi=160);plt.close(fig)

text=r'''
\subsection{Training frequency, evaluation frequency and unequal feature prevalence}
\label{frequency-meaning-clarification}
\textbf{Two different questions.} Write $p_{\rm train}$ for the probability used
to train an encoder and its detector, and $p_{\rm eval}$ for the probability
used to score that frozen model. For a learned representation, risk depends
on both, as well as on the geometry actually selected by training. A heatmap
with $p_{\rm train}=.2$ in its title and $p_{\rm eval}$ on its horizontal axis
asks: how does a \emph{single frozen model} behave when concept frequencies
change? It does not show learning at every horizontal coordinate. The label
``$p$ fixed'' without identifying which probability is ambiguous and should
not be used. Training at several frequencies and evaluating each at its own
training frequency is a different, matched-distribution experiment.

For example, $p_{\rm train}=.2$ and $p_{\rm eval}=.4$ means that training gave
each concept 20\% presence weight, whereas scoring gives each concept 40\%
presence weight. The encoder, normalization and thresholds remain frozen.
Because all 32 concept states were rendered, changing $p_{\rm eval}$ in the
existing experiments changes their probability weights. It does not require
new images or new training. This is a deliberate frequency-shift evaluation,
but its conclusions must be named accordingly.

\textbf{Common probability is an explicit simplifying assumption.}
The five-concept experiments give every feature the same presence probability
$p$, independently. Equal probabilities do not mean equal labels on an input:
one input can have zero concepts and another several. Also, ``sparse'' here
means a low probability of presence. It is distinct from a learned code vector
being small, from low feature importance, and from sparse neural activations.
The two-feature analytic derivation already allows unequal $p_1,p_2$; its
symmetric plotted slices set them equal. Heterogeneous five-feature training
has not been tested by the homogeneous heatmaps.

\textbf{Generalization of the existing risk calculation.}
For independent concepts with individual probabilities $0<p_i<1$, independence
gives the state probability
\[
 P_{\boldsymbol p}(b)=\prod_{i=1}^n p_i^{b_i}(1-p_i)^{1-b_i}.
\]
Fix a code and detectors before evaluation. Conditional Gaussian error
$e_i(b,\sigma)$ is unchanged: prevalence changes state probabilities, not the
Gaussian calculation for a fixed state. Thus linearity of expectation gives
\[
 R(\boldsymbol p,\sigma)=\sum_bP_{\boldsymbol p}(b)\sum_{i\in D}e_i(b,\sigma)
               +\sum_{i\in C_0}p_i+\sum_{i\in C_1}(1-p_i).
\]
To see each constant term, an always-absent output is wrong exactly when its
concept is present, an event of probability $p_i$; an always-present output
is wrong with probability $1-p_i$. The equal-frequency formula follows by
setting every $p_i=p$. This is a direct extension of the same expectation,
not a novel probability theorem or an empirical result for mixed rarity.
If concepts are correlated, use their joint state distribution instead of
the independent product. To vary unequal prevalences in a two-axis figure,
declare a path $\boldsymbol p(q)$ and put the path parameter $q$ on the axis;
a single scalar $p$ cannot specify an arbitrary prevalence vector.

\textbf{Audit of the experiments already reported.}
\begin{itemize}
\item Fixed $n=2,m=1$ and fixed $n=5,m=2$ pentagon: no representation training
is involved in those risk diagrams. Their horizontal axis is the common
evaluation probability for a prescribed code, so there is no fixed training
probability to sweep.
\item The three original detection-trained toy codes and the original prescribed
CNNs were trained at $p_{\rm train}=.2$. Their heatmaps sweep $p_{\rm eval}$ with
geometry and decoder frozen. Four CNN seed replications test the matched
$p_{\rm train}=p_{\rm eval}=.2$ slice.
\item The subsequent recovered toy experiment \emph{did train separately} at
$p_{\rm train}=.10,.20,.35,.50,.65,.80$, with three starts at each. Those matched
frequency comparisons are not merely reweighting one $.2$ model. Their
recovery status, rather than the failed initial batch, governs interpretation.
\item The three learned-toy-code visual transfers use only the $.2$ toy codes
and image-training probability $.2$. They compare geometry starts, not image
training frequencies.
\item The task-label-trained CNN experiment also trains at $.2$. Its colored
heatmap is a frequency-shift evaluation. Black uses actual clean calibration
codes; dashed green uses a training-only additive approximation. The green
curve passed the $.2$ crossing-location test but failed its full-curve criterion.
\end{itemize}
The color of a curve is not a fixed method identifier across all older figures.
In the original prescribed-code CNN plot, black denotes the ideal toy code and
green denotes calibration-image predictions. In the task-label plot, black
denotes calibration predictions and green the additive approximation. Each
caption must identify those methods explicitly. Qualitative clean/noisy reversal
is prior knowledge; its reproduction alone does not establish novelty.
The quantitative conditional-boundary evidence and its assumptions are the
claim under evaluation.
'''
(H/'clarification.tex').write_text(text,encoding='utf8')
notes=R/'output/overleaf/monosemanticity_notes/main.tex'
deriv=R/'research_notes/volume2.tex'
paper=R/'output/overleaf/project1_n_gt_m_paper/main.tex'
for file in [notes,deriv,paper]:shutil.copy(file,H/(file.parent.name+'_'+file.name+'.before'))
s=notes.read_text(encoding='utf8')
assert 'frequency-meaning-clarification' not in s
s=s.replace(r'\subsection{Research question and the completed progression}',text+'\n'+r'\subsection{Research question and the completed progression}',1)
s=s.replace('figures/repaired_learning_heatmap_20261008.png','figures/learned_toy_frequency_clarified.png')
s=s.replace('figures/visual_detection_boundary_20261008.png','figures/prescribed_visual_frequency_clarified.png')
# Include the recently completed task-trained result and exact color meanings.
addition=r'''
\subsection{Task-label-trained visual result and its frequency interpretation}
The subsequent $n=5,m=2$ CNN test removes code-coordinate targets: two encoders
learn from concept labels at $p_{\rm train}=.2$. Centered training signal energy
is matched, which differs from the toy dictionary-energy constraint. Clean
summed risks are $.333890$ for sharing and $.600000$ for mono. A prediction
frozen from clean calibration examples places the crossing at $.321642$;
held-out noise draws give bracket $[.315,.320]$. Root error $.004142$ and
maximum $.2$-slice curve error $.009426$ pass the respective $.025$ and $.03$
criteria. The training-only additive approximation predicts $.309517$ and
passes the root criterion, but its curve error $.150567$ \textbf{fails}.
One initialization and synthetic marks with bottleneck noise are used.
The mono decoder reads two coordinates and omits three outputs; this does
not prove its encoder internally represents only two concepts. Independent
weight-to-code, loss and bootstrap replay pass. The full assumptions and
derivation are recorded in Volume II, Section 8.53.
\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{figures/task_frequency_clarified.png}
\caption{One task-trained model pair, fixed $p_{\rm train}=.20$. Left sweeps
$p_{\rm eval}$ and test noise. Black: clean-calibration equality contour;
green dashed: additive training-code approximation. Right is only the
matched $p_{\rm eval}=p_{\rm train}=.20$ slice. These are not CNNs retrained
at every horizontal probability. All five features share the stated probability.}
\end{figure}
'''
s=s.replace(r'\section{Controlled visual validation of the five-concept boundary}',addition+'\n'+r'\section{Controlled visual validation of the five-concept boundary}',1)
notes.write_text(s,encoding='utf8')
for a,b in [('learned_toy_clarified.png','learned_toy_frequency_clarified.png'),('prescribed_visual_clarified.png','prescribed_visual_frequency_clarified.png'),('task_boundary_clarified.png','task_frequency_clarified.png')]:shutil.copy(H/a,notes.parent/'figures'/b)
s=deriv.read_text(encoding='utf8');assert 'frequency-meaning-clarification' not in s
s=s.replace(r'\chapter{Project 2: the correct meaning of the covariance recursion}',text+'\n'+r'\chapter{Project 2: the correct meaning of the covariance recursion}',1)
s=s.replace(r'../project1_toy/task_learned_visual_20261009/run_v1/boundary.png',r'../project1_toy/frequency_clarification_20261009/task_boundary_clarified.png')
deriv.write_text(s,encoding='utf8')
s=paper.read_text(encoding='utf8')
s=s.replace(r'\section{Interpretation and limits}',r'''\subsection{Two frequency variables and homogeneous prevalence}
All symmetric five-feature comparisons use a common independent concept
probability, not separately chosen rare/common features. Write $p_{\rm train}$
for training and $p_{\rm eval}$ for evaluation. Original learned-toy and CNN
heatmaps fix $p_{\rm train}=.2$ and sweep $p_{\rm eval}$, keeping models frozen.
The six-frequency recovered toy experiment trains separately at each stated
frequency. The original image experiments do not. Accordingly, the image
heatmaps establish frequency-shift behavior for those models rather than a
matched-distribution image-training phase diagram. The two-feature analytic
formula permits distinct $p_1,p_2$; the five-feature heatmaps do not test mixed
rarity. The known qualitative reversal alone is not the novelty claim.

\section{Interpretation and limits}''',1)
paper.write_text(s,encoding='utf8')
for folder in ['task_learned_visual_20261009','visual_learned_boundaries_20261009','visual_detection_boundary_20261008','detection_repair_20261008','visual_seed_replication_20261008']:
    path=R/'project1_toy'/folder/'README.md'
    with path.open('a',encoding='utf8') as f:f.write('\n\n## Frequency notation clarification (2026-10-09)\n\nDistinguish p_train from p_eval. The learned toy/image experiments in this folder train at p_train=.2; their horizontal frequency heatmaps sweep p_eval while preserving models and detectors. Fixed prescribed toy codes have no representation-training frequency. All five features have the same independent activation probability in each distribution, not heterogeneous p_i. A p_eval=.2 noise slice differs from a training-frequency sweep. Earlier figures remain archived; relabelled plots and the cross-experiment audit are in ../frequency_clarification_20261009/. Curve colors have method-specific meanings: read the caption. No raw values or frozen predictions were changed.\n')
with (R/'project1_toy/plan.md').open('a',encoding='utf8') as f:f.write('\n\n## 2026-10-09: frequency interpretation correction\n\nExplicitly separated p_train (learned model distribution) and p_eval (frozen-model scoring). Existing CNN heatmaps are frequency-shift diagrams, not retraining across p. Fixed dictionaries have no p_train. Toy recovery already trained .10,.20,.35,.50,.65,.80 with3starts each. Allfive-feature empirical diagrams use homogeneous independent p; heterogeneous p_i is a derived weighting generalization, not a completed experiment. Relabelled figures preserve original values; all archived run files stay unchanged. Updated main research notes, derivations and focused manuscript. The next necessary CNN test should vary p_train and use p_eval=p_train, before pursuing heterogeneous frequencies or new architectures.\n')
(H/'README.md').write_text('Frequency clarification only. No experiments rerun, outcomes changed, or original run files modified. Figures regenerated from saved arrays. Training and evaluation probabilities now have separate names. Five-feature experiments use a common independent probability; unequal p_i formula is derived, not experimentally validated. Updated sources: research_notes/volume2.tex, output/overleaf/monosemanticity_notes/main.tex and output/overleaf/project1_n_gt_m_paper/main.tex.\n',encoding='utf8')
print('Updated frequency explanations and labels; original arrays and frozen artifacts preserved.')
