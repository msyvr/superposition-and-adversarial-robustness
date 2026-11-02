"""Full derivations and bounded outcomes for the mentor meeting."""
from pathlib import Path
import json,shutil
H=Path(__file__).resolve().parent;R=H.parents[1]
b=json.loads((H/'boundary_v1/results.json').read_text());s=json.loads((H/'scale_v1/results.json').read_text());c=json.loads((H/'cnn_replication_v1/results.json').read_text())
for directory in ['boundary_v1','scale_v1','cnn_replication_v1']:
    v=json.loads((H/directory/'verification.json').read_text());assert v['status']=='verified'
tex=r'''
\section{Budget matching, learned geometry, seed replication and a scale-measurement pilot}
\label{sec:mentor-meeting-20261014}
These bounded follow-ups address two different questions. The boundary analysis
asks whether a task-trained CNN resembles the fixed pentagon once a resource
convention is matched, and whether its result replicates or transfers to pixel
corruption. The measurement pilot asks whether rescaling fixed known data can
change an SAE-based effective-feature count. It is not an adversarial-training
experiment. Previously observed outcomes remain intact; these follow-ups are
registered after those observations and are not independent confirmations of
the original hypothesis. No large load/importance sweep is introduced.

\subsection{Training-only concept directions and the budget being matched}
\textbf{Assumptions and definition.} Let $b_i$ be independent Bernoulli variables
with rates $p_i\in(0,1)$, and let $h(a,b)$ be a learned code on a nuisance
background $a$. In this experiment every training background has all32 states;
expectations weight each state by its generating probability and average
uniformly over backgrounds. Fit, using training data only,
\[
 h=\mu+A(b-\boldsymbol p)+r,\qquad A=[a_1,\ldots,a_5].
\]
This is a least-squares approximation to a nonlinear CNN, not an assertion that
the network has an exact additive dictionary. Minimize
$\mathbb E\|h-\mu-A(b-\boldsymbol p)\|^2$. Differentiation in the intercept
gives $\mathbb E r=0$, hence $\mu=\mathbb E h$. Differentiation in $A$ gives
$\mathbb E[r(b-\boldsymbol p)^\top]=0$. Since independence yields
$\operatorname{Cov}(b)=\operatorname{diag}(p_i(1-p_i))$, its positive diagonal
is invertible and
\[
 a_i=\frac{\mathbb E[(h-\mu)(b_i-p_i)]}{p_i(1-p_i)}.
\]
This identity provides an independent covariance check of the weighted
least-squares implementation. Expanding the centered signal energy gives
\[
 \mathbb E\|h-\mu\|^2
 =\sum_i p_i(1-p_i)\|a_i\|^2+\mathbb E\|r\|^2,
\]
because all cross-feature covariance terms and the residual cross term vanish
by the normal equations. For equal rates this is
$p(1-p)\|A\|_F^2+\mathbb E\|r\|^2$. Therefore matching centered signal energy
two does \emph{not} match dictionary energy two. In the actual saved CNNs,
the fitted shared-dictionary energies are22.174898,12.110835 and8.319907 at
$p=.10,.20,.40$, despite centered training signal energy two in each.

Held-out residual-energy fractions for shared encoders are respectively
$0.004468$, $0.034207$ and $0.005942$; the mono controls give
$0.012645$, $0.011379$ and $0.011215$. The fitted directions are unequal in
strength. At $p=.20$, the shared column norms are approximately
$(1.764,.771,2.339,.969,1.413)$. The mono encoder's three columns outside its
two finite readouts carry fitted energy $0.002444$, small but nonzero.
A restricted readout is not proof of an exactly two-concept encoder. Small
residual energy alone cannot certify small classification error near thresholds.

\subsection{Rescaling codes and thresholds without changing clean decisions}
For a frozen detector $\widehat b_i=\mathbf1\{v_i^\top h>t_i\}$ and $c>0$,
replace $h$ by $ch$ and $t_i$ by $ct_i$. The inequality is multiplied by
a positive constant and is unchanged, including its strict tie convention.
Under fresh isotropic code noise $\xi_\sigma$,
\[
 v_i^\top(ch+\xi_\sigma)>ct_i
 \ \Longleftrightarrow\ 
 v_i^\top(h+\xi_\sigma/c)>t_i.
\]
The Gaussian distribution of $\xi_\sigma/c$ has standard deviation $\sigma/c$.
Thus $R^{(c)}(\sigma)=R(\sigma/c)$ for one model. If \emph{both} compared models
use the same factor, the whole gap and its crossings rescale by that factor.
If their factors differ, the new gap is
$R_S(\sigma/c_S)-R_M(\sigma/c_M)$, so there is no single universal rescaling
of the original gap's crossing. For an additional translation $d$, use
$h'=c(h-d)$ and $t_i'=c(t_i-v_i^\top d)$; the same proof applies.

Two declared proxy conventions are evaluated. Total fitted dictionary energy:
$c=\sqrt{2/\|A\|_F^2}$. RMS amplitude over concepts with finite readouts:
$c=\sqrt{|D|/\sum_{i\in D}\|a_i\|^2}$. Here $|D|$ is five for sharing and
two for mono. This matches an \emph{average} amplitude, not every individual
column norm; a single scalar cannot equalize unequal column norms. These
are train-fitted dictionary proxies for the CNN, not physical CNN weight-norm
constraints. Constant outputs remain constants and all errors still count.

The ideal pentagon uses column amplitude $\sqrt{2/5}$ under total energy two,
or amplitude one under the RMS convention. Mono has two orthogonal unit
columns under both. When centering ideal codes, subtract $W\boldsymbol p$
and translate thresholds as above. This prevents centering itself from
changing the decisions. Calibration and test risk use the exact frozen-score
Gaussian identity with actual head norms, while held-out simulated losses use
the archived draws. No model, detector or threshold is retuned on test outcomes.

\begin{center}\small\begin{tabular}{llll}\toprule
$p$ & Convention & Fixed-pentagon root & CNN observed bracket\\\midrule
.10 & fitted energy two & .150409 & [.140,.145]\\
.20 & fitted energy two & .171085 & [.130,.135]\\
.40 & fitted energy two & .840059 & [.110,.115]\\
.10 & readout RMS one & .270266 & [.270,.275]\\
.20 & readout RMS one & .426533 & [.215,.220]\\
.40 & readout RMS one & none through1.5 & [.180,.185]\\\bottomrule
\end{tabular}\end{center}

These comparisons are post hoc and are not the original registered CNN
prediction passes. At $p=.20$ and $.40$, the prescribed pentagon does not
predict the observed CNN crossing under either declared proxy convention.
At $.10$, both ideal roots meet the older absolute $.025$ tolerance, but only
the RMS-one case falls inside the observed bin. This numerical finding does
not refute a theorem about the fixed pentagon: training selected a different
representation and readout. Nor does an approximate fitted dictionary establish
an exact implementation of the mentor's proposed normalization. The direct
comparison of the old raw CNN root $.32$ against the pentagon root $.171$
was not itself a fair matched-budget test; the table is the explicit repair.
Independent covariance fits, source hashes, clean-decision preservation,
separate Gaussian state loops and all saved-noise losses pass verification.

\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{FIGROOT/boundary_v1/budget_matched_boundaries.png}
\caption{Each column fixes a training/evaluation frequency. Top row matches
total fitted dictionary energy; bottom row matches readout-concept RMS amplitude.
Horizontal axis: noise after rescaling. Vertical axis: shared-minus-mono
expected errors. Orange is the fixed pentagon, black the measured CNN
calibration prediction and points held-out noise draws. Matching resource
proxies does not force matching geometries or crossings.}
\end{figure}

\subsection{Three freely learned CNN initializations and pixel corruption}
The earlier $p=.20$ pair is reused, with two added initializer seeds2026101420
and2026101430. Each shared/mono pair begins from common encoder parameters.
All images, architecture, 80epochs, weighted BCE surrogate, final-iterate rule,
normalization and decoder families remain fixed. BCE is a training surrogate;
it is not the toy's exact Gaussian detection-training objective. The two new
pairs are frozen with calibration predictions before test scoring. The reference
pair and its prior result were already known. Test backgrounds and16code-noise
draws are reused across seeds; this measures initialization variability on one
dataset, not independent dataset replication.

\begin{center}\small\begin{tabular}{llll}\toprule
Encoder seed & Clean shared/mono risk & Calibration root & Observed bracket\\\midrule
20261110 & .331480 / .600000 & .321642 & [.320,.325]\\
2026101420 & .332210 / .600000 & .300217 & [.300,.305]\\
2026101430 & .342550 / .600000 & .309281 & [.305,.310]\\\bottomrule
\end{tabular}\end{center}
All three pass the $.025$ crossing-midpoint tolerance and $.03$ full-curve
tolerance; maximum curve errors are respectively $.012354$, $.014280$ and
$.007012$. This replicates the conditional calibration-based bottleneck
prediction across the three tested initializations, not the pentagon predictor.

Pixel corruption is separately registered as descriptive, with no predicted
crossing: add Gaussian noise to images in $[0,1]$, then clip to $[0,1]$.
The grid is $0,.01,.02,.04,.08,.12,.20,.30,.40$, with four paired noise draws
per nonzero level and128backgrounds, each with all32states. Normalizers and
detectors remain frozen. At $.40$ the shared-minus-mono gaps are
$-.037782,+.084473,-.045617$ across the three seeds. Only the second seed
crosses on the tested grid, between $.30$ and $.40$; no crossing is observed
for the other two through $.40$. No extra severity is added to obtain a
preferred outcome. Pixel clipping and the nonlinear CNN make this a different
noise channel from Gaussian bottleneck perturbations. The result does not
establish a reproducible common pixel-noise boundary or a pixel-noise forecast.

\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{FIGROOT/cnn_replication_v1/cnn_three_seeds_and_pixel_noise.png}
\caption{Three initialization seeds at matched $p=.20$. Left: bottleneck-noise
risk gaps, all reversing. Right: clipped Gaussian pixel noise; only one seed
reverses on the tested grid. These are different noise axes, not one shared
noise scale. Negative gaps favor sharing.}
\end{figure}

\subsection{What scale can change in an SAE measurement}
This instrument pilot uses five independent orthogonal features with presence
rates $(.02,.05,.10,.20,.40)$ and Uniform$[0,1]$ nonzero amplitudes. The dictionary
and latent data are fixed across scales. There are8192training and4096held-out
samples. This is not a mixed-frequency CNN experiment. Let $Z$ be SAE codes and
define $q_i=\mathbb E|Z_i|/\sum_j\mathbb E|Z_j|$ and
$F(Z)=\exp(-\sum_iq_i\log q_i)$. This $q_i$ is a normalized share, not the
Bernoulli presence probability $p_i$. For fixed $Z$ and $c>0$, numerator and
denominator both multiply by $c$, so $q_i(cZ)=q_i(Z)$ and $F(cZ)=F(Z)$.
The generating law has mean latent magnitudes $p_i/2$, giving known
usage-weighted count $3.413856$, distinct from the literal five concepts.
This is a diversity reference, not a proof of a minimum required neuron count.

The measurement pipeline refits an SAE at each input scale, so its outputs
need not be a uniform scaling of the original codes. For the released tied
ReLU SAE, define
\[
 Z_{A,b}(X)=\operatorname{ReLU}(XA^\top+b),\qquad
 \widehat X=Z_{A,b}(X)A,
\]
and, for $N$ examples in $d$ input dimensions and $D$ SAE atoms,
\[
 L_\lambda(A,b;X)=\frac1{Nd}\sum_{a,j}(X_{aj}-\widehat X_{aj})^2
 +\frac\lambda{ND}\sum_{a,i}|Z_{A,b}(X)_{ai}|.
\]
ReLU positive homogeneity gives
$Z_{A,cb}(cX)=cZ_{A,b}(X)$ and $\widehat{cX}=c\widehat X$ under this
parameter mapping. Substitution proves
\[
 L_\lambda(A,cb;cX)=c^2 L_{\lambda/c}(A,b;X).
\]
With no extra regularizer or constraint breaking the bias mapping, this is
a bijection of the two parameter spaces. Infima correspond, and if minima
are attained their minimizing sets correspond. It does not assert that the
same numerical bias minimizes both losses, or that finite Adam trajectories
reach corresponding points. This is an elementary homogeneity identity,
not a newly discovered general SAE theorem. The count of the two explicitly
mapped code matrices is identical; independently trained outputs may differ.

Use the published class/loss with20dictionary atoms, three paired seeds,
150Adam epochs, minibatch256, learning rate $.001$. Input scales are
$.5,1,2,4$ at fixed $\lambda=.1$; unscaled-input controls use matching penalties
$.2,.1,.05,.025$. All final models and traces are retained. The unscaled
count-validation gate (normalized held-out MSE at most $.10$ and count within
20\% of the known usage reference, in all three seeds) passes. Counts across
the three seeds are:
\begin{center}\small\begin{tabular}{llll}\toprule
Scale & Seed1 & Seed2 & Seed3\\\midrule
.5 &3.4396&3.4429&3.4389\\
1 &3.4361&3.4395&3.4360\\
2 &3.4671&3.5891&3.4379\\
4 &4.7202&3.8609&4.1855\\\bottomrule
\end{tabular}\end{center}
The mean count rises23.81\% from scale1 to4, despite unchanged generating
geometry and latent usage. It is nearly unchanged from $.5$ to1, so strict
monotonic growth over every step is not established. Normalized reconstruction
error falls as the relative sparsity penalty weakens. The objective identity
passes a direct numerical check, but the proposed5\% correspondence of
\emph{trained counts} fails in two of three seeds at scale4 (about11.0\% and
6.3\% differences). Thus the pipeline shows scale sensitivity, while the
stronger finite-training equality does not uniformly hold.

A tied TopK prototype ($k=2$,20atoms, same training budget) provides only a
prototype reconstruction control, not a reproduction of Gorton's full SAE
recipe or auxiliary loss. Its normalized reconstruction errors vary with scale
and seed, so finite-training scale invariance is not demonstrated. Its entropy
counts are archived diagnostics, not Gorton and Lewis's proposed measurement.
Independent NumPy inference from all36saved models reproduces codes,
reconstructions, normalized errors and effective counts within stated floating
precision. No adversarially trained network or published slope is tested here;
these results cannot yet explain the published disagreement.

\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{FIGROOT/scale_v1/scale_pilot_measures.png}
\caption{Measurement pilot on fixed orthogonal data. Left: effective count
from separately trained published tied L1 SAEs; dashed line is the known
latent usage count. Right: normalized reconstruction error of a TopK prototype.
Thin lines are individual seeds, thick lines seed means, not confidence
intervals. The instruments and their outputs are different.}
\end{figure}

\subsection{Scientific review and stopping decision}
The boundary evidence now includes train-fitted budget matching and a
three-initialization freely learned CNN result. It does not establish a
universal pentagon crossing, a causally isolated monosemanticity effect,
globally optimal learned geometry or a common pixel-noise boundary. The
scale pilot establishes that the measurement pipeline can respond to scale
in a known setting; it does not show that either published adversarial-training
conclusion is an artifact. The scale-penalty finite-training mismatch and
prototype limitations remain explicit. A same-real-model measurement and
scale-control comparison is still needed for the dispute claim. No further
seeds, severities or architectures are searched in this bounded batch.
Code, protocols, all saved outputs, provenance and independent verifiers:
\path{project1_toy/mentor_meeting_20261014/}.
'''
(H/'section.tex').write_text(tex,encoding='utf8')
paths=[(R/'research_notes/volume2.tex',r'\chapter{Project 2: the correct meaning of the covariance recursion}',tex.replace(r'\section{Budget matching, learned geometry, seed replication and a scale-measurement pilot}',r'\section{Budget matching, learned geometry, seed replication and a scale-measurement pilot}'),'../project1_toy/mentor_meeting_20261014'),(R/'output/overleaf/monosemanticity_notes/main.tex',r'\appendix',tex,'figures/mentor_meeting_20261014')]
for path,marker,body,root in paths:
    old=path.read_text(encoding='utf8');assert r'\label{sec:mentor-meeting-20261014}' not in old;assert marker in old
    shutil.copy(path,H/(path.parent.name+'_before_meeting.tex'));old=old.replace(marker,body.replace('FIGROOT',root)+'\n'+marker,1).replace('continuation occupy Sections 13--26.','continuation occupy Sections 13--27.');path.write_text(old,encoding='utf8')
    if path.name=='main.tex':
        dest=path.parent/'figures/mentor_meeting_20261014'
        for directory,name in [('boundary_v1','budget_matched_boundaries.png'),('cnn_replication_v1','cnn_three_seeds_and_pixel_noise.png'),('scale_v1','scale_pilot_measures.png')]:
            (dest/directory).mkdir(parents=True,exist_ok=True);shutil.copy(H/directory/name,dest/directory/name)
review='''# Scientific teacher review and stop decision

Paper-critical gaps were comparable budgets/learned geometry for the boundary question, and measurement validity for the dispute question. The smallest registered analyses and pilot have completed, including an explicitly registered three-seed CNN/pixel follow-up. No further settings were selected after outcomes.

Proof review: Bernoulli covariance normal equations require independent features with rates strictly between0and1 and weighted all-state training; the fitted CNN dictionary is approximate. Energy decomposition uses training orthogonality, not an assumed holdout equality. Code/threshold scaling preserves decisions; common crossing scaling applies only with a common factor for both models. RMS amplitude is an average over finite-readout concepts; it does not make individual amplitudes equal. Actual Gaussian detector head norms retained. SAE objective homogeneity maps biases and penalties, but does not equate finite training runs. Effective-count shares differ from activation probabilities and count literal features only under extra assumptions. All derivations are integrated into the derivation source/PDF.

Interpretation: pentagon prediction fails at .20/.40 under the declared approximate budget proxies; no universal-theorem falsification follows. Three-seed calibrated bottleneck predictions pass; only one pixel-noise run crosses by .40, so do not sell pixel transfer as reproduced. Scale pilot unscaled truth/reconstruction gate passes and count rises at scale4, but5% scaled/penalty optimization agreement fails in2/3seeds there. TopK control is a prototype and not used to claim an exact paper replication. No adversarial-training disagreement is explained yet. New main-track novelty is not established by this batch alone.

Next necessary decision: mentor chooses whether the next central evidence is boundary mechanism under pixel corruption, or exact published-measure scale controls on one common real representation. Do not launch the full load/importance grid, architecture sweep or adversarial network training merely to accumulate outputs. Stop this batch after verification and document delivery.
'''
(H/'TEACHER_REVIEW.md').write_text(review,encoding='utf8')
summary='''# Verified pre-meeting results — 14 October 2026

## Boundary plan

1. Corrected the budget comparison. For p=.20, equal fitted dictionary energy2 yields ideal pentagon crossing .171085 vs CNN observed [.130,.135]; RMS-readout amplitude1 yields .426533 vs [.215,.220]. The unrescaled .32 vs .171 comparison was not budget matched. These new normalizations use a training-fitted approximate dictionary and are not exact per-column amplitude matching.
2. Measured training-only concept geometry at .10/.20/.40. Shared test residual fractions .004468/.034207/.005942; concept strengths differ. CNN learns geometry, not an exact prescribed pentagon. No additional representation training for this analysis.
3. Added two CNN initialization pairs at p=.20, keeping the first pair as an explicitly reused reference. Allthree calibration predictions pass: .321642 vs [.320,.325], .300217 vs [.300,.305], .309281 vs [.305,.310]. Allthree full-curve tolerances pass. Training uses the existing weighted BCE surrogate, not exact Gaussian detection loss. Same data, no new dataset replication.
4. Pixel noise tested separately, clipped Gaussian on[0,1] images, four draws at each fixed severity. Only1/3seeds crosses, between .30and.40;2/3still favor sharing at .40. No common pixel-noise boundary or theory prediction established. No severity extension or seed replacement.

## Dispute plan

5. Known-data scale pilot, five orthogonal concepts with unequal rates, fixed latent data/dictionary, published tied L1 SAE implementation,20atoms,3seeds. Baseline reconstruction/count gate passes. Latent usage count3.413856, not the literal5concepts. Mean SAE effective count grows from3.4372 at scale1 to4.2555 at scale4 (+23.81%), while geometry/latent usage are fixed. A measurement sensitivity result, not yet an explanation of adversarial training.
6. Objective homogeneity verifies, but scaled-input vs matching-penalty trained counts miss5% correspondence for2/3seeds at scale4. All results retained. TopK prototype reconstruction is not exactly scale-invariant in finite training; not a reproduction of Gorton's full recipe.

## Reproduce and verify

PROTOCOL.md and CNN_REPLICATION_PROTOCOL.md state settings, known prior results and stopping rules. Scripts: boundary.py/verify_boundary.py; scale_pilot.py/verify_scale.py; cnn_replication.py/verify_cnn.py. Use run_with_workspace_storage.ps1 and D:/iaifi_env/Scripts/python.exe. Runners refuse to overwrite output folders. Every model, score array, noise seed/hash, snapshot, prediction and audit is saved in boundary_v1,scale_v1,cnn_replication_v1. All independent verifiers passed; CNN pixel inference audit samples first128images at3levels for all6models and replays all saved-code risks/hash records. It does not claim full inference replay for every pixel-corrupted image.

Existing experimental records and claude_agent are untouched. Full derivations and results appended to research_notes/volume2.tex and output/overleaf/monosemanticity_notes/main.tex; compiled PDFs and Overleaf package updated. See TEACHER_REVIEW.md for scientific limits and stopping decision. No NCSA access was needed for this bounded batch.
'''
(H/'README.md').write_text(summary,encoding='utf8')
with (R/'project1_toy/plan.md').open('a',encoding='utf8') as f:f.write('\n\n## 2026-10-14: bounded mentor-meeting evidence\n\n'+summary+'\n')
print('Full derivations, all outcomes and scientific review documented.')
