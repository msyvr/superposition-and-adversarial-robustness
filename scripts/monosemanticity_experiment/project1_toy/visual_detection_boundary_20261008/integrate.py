import json,shutil
from pathlib import Path
H=Path(__file__).parent;W=H.parents[1];O=H/'run_v1'
r=json.loads((O/'result.json').read_text());v=json.loads((O/'independent_verification.json').read_text());assert v['status']=='verified'
source=W/'research_notes/volume2.tex';s=source.read_text(encoding='utf-8');assert '% BEGIN VISUAL DETECTION' not in s
section=r'''
% BEGIN VISUAL DETECTION
\section{A learned image bottleneck preserves the controlled detection boundary}
\paragraph{Question and controlled intervention.}
The exact fixed-pentagon risk and its boundary already exist. This test asks
whether that boundary remains useful when a CNN learns its two-dimensional
code from images rather than receiving the binary concept vector at inference.
It preserves five binary targets, fixed mono and pentagon decoder rules, target
dictionary energy two, and Gaussian noise added to the code. It is a controlled
semi-synthetic vision experiment. The desired geometry is imposed by supervised
code targets; naturally learned semantic geometry is not claimed.

\paragraph{Image construction, splits and training.}
Use existing CIFAR-10 grayscale backgrounds with five distinct visual marks:
disk, vertical bar, cross, ring and triangle, at fixed locations with
one-pixel position jitter and intensity in $[.75,.95]$. Each background has all
32 possible concept states, with identical nuisance for all states in a group.
Training uses 64 official-training backgrounds; calibration uses 32 disjoint
official-training backgrounds; evaluation uses 128 official-test backgrounds.
The model sees images only. Its labels specify supervised code targets during
training and true concept states for error counting, not inputs at inference.

Both CNNs have Conv$(3,8,5,2,2)$, ReLU, Conv$(8,16,3,2,1)$, ReLU,
flatten, Linear$(1024,32)$, ReLU, Linear$(32,2)$. They start with identical
initial weights and use Adam at $.005$, batch 128, exactly 80 epochs with a
300-second/model cap and four CPU threads. Neither run hits the cap.
Let $f_k(I_{a,b})\in\mathbb R^2$ be network $k$'s code for background $a$
and concept state $b$. Training minimises the weighted code-realisation loss
\[
 L_k=\frac1{N_{\rm train}}\sum_a\sum_{b\in\{0,1\}^5}
 P_{.2}(b)\,\|f_k(I_{a,b})-W_kb\|^2.
\]
The fixed $W_k$ is the energy-two pentagon or the two-unit-column mono code.
This loss teaches the specified geometry; it is not a search for a detection-
optimal dictionary, and is distinct from the previous reconstruction-trained
toy encoder. Detection heads are fixed from the original code comparison.
Energy equality applies to the target dictionaries, not a constraint on total
CNN parameter norm or an assertion of exact equality of their realised codes.
Final recorded training losses are $.00049059$ (sharing) and $.00017014$ (mono).
Final models, all histories and all image arrays are saved; no best-epoch choice.

\paragraph{Prospective prediction with and without perception error.}
The original ideal prediction substitutes $W_kb$ into the detector risk.
For a learned image, define the clean conditional score
\[
 \mu_{k,i}(a,b)=v_{k,i}^\top f_k(I_{a,b}).
\]
After adding $\xi\sim N(0,\sigma^2I_2)$ independently to the bottleneck,
its score is $\mu_{k,i}(a,b)+v_{k,i}^\top\xi$.
All active detector directions have unit norm, so this is Gaussian with
variance $\sigma^2$. Presence errors are lower tails, absence errors upper
tails; hence for an image group $A$ the exact conditional risk is
\[
 R_k^A(p,\sigma)=\frac1{|A|}\sum_{a\in A}\sum_bP_p(b)
 \sum_{i\in D_k}
 \Phi\!\left(-\frac{(2b_i-1)(\mu_{k,i}(a,b)-t_{k,i})}{\sigma}\right)
 +|C_{0,k}|p.
\]
Use strict deterministic decisions at zero noise. Sharing retains all five
midpoint detectors; mono retains two and predicts absence for three.
Detector-output independence is unnecessary because risks add expectations.
The ideal formula uses $f_k(I_{a,b})=W_kb$. The calibration prediction averages
the measured clean calibration codes, without threshold tuning. It thus
includes perception error but does not claim to be the unchanged ideal formula.
Code-noise Gaussianity is exact here; pixel corruption would be a different test.

\paragraph{Registration and prerequisites.}
Before constructing or scoring test images, freeze ideal and calibration risk
grids, model hashes, source/protocol hashes and registration time. Training must
finish, sharing must have a strict calibration clean advantage, and calibration
must predict a reversal on the fixed noise grid. These prerequisites pass.
The ideal $p=.20$ crossing is $.17108537$; calibration predicts $.16849808$.
Calibration clean risk difference is $-.20632$. Unweighted code RMS errors over
all 32 states are $.09574$ and $.10268$, so the realised codes are not asserted
to be perfect binary-derived codes.

\paragraph{Held-out test and all reported outcomes.}
Evaluate all 32 states for each of 128 unseen official-test backgrounds, with
16 Gaussian draws per background/state. Share draws between models. Frequencies
are $.05,.075,\ldots,.80$; noise levels are $.025,.050,\ldots,1.50$ plus a
separate clean evaluation. Reweight all states with their specified Bernoulli
probabilities instead of selecting frequency-dependent test subsets.
At $p=.20$, held-out clean summed errors are
\[
 R_{\rm sharing}=.39495,\qquad R_{\rm mono}=.60000,\qquad
 \Delta=-.20505.
\]
Noise reverses that advantage between $.150$ and $.175$. Both prospective
crossing predictions fall inside this bracket. The bracket midpoint is $.1625$;
absolute midpoint deviations are $.00859$ for ideal and $.00600$ for calibration.
These are grid-resolution summaries, not exact measured roots. The registered
calibration-transfer tolerance was $.05$ and passes.
\begin{figure}[htbp]\centering
\includegraphics[width=.95\textwidth]{figures/visual_detection_boundary_20261008.png}
\caption{Controlled image CNN detection comparison. Colours are simulated
held-out sharing-minus-mono errors; blue favors sharing, red favors mono.
Black is the existing ideal mathematical boundary; dashed green is the
calibration-only prediction frozen before test scoring. The comparison is
Gaussian bottleneck corruption, not image-pixel corruption.}
\end{figure}

\paragraph{Uncertainty and independent verification.}
Resample 128 whole background groups 256 times, keeping their states and noise
draws together. The conditional 95\% clean-gap interval is
$[-.207669,-.201681]$. All bootstrap replicates locate their first crossing
in the same grid bin. Their midpoint interval therefore degenerates to $.1625$;
this does not establish zero uncertainty or precision beyond the noise-grid
width $.025$. It also does not account for variation across trained networks.
An independent verifier checks all frozen hashes, prediction-before-test timing,
training/calibration split disjointness and official-test provenance. It replays
every stored background/state/noise loss, agreeing exactly, and recomputes the
ideal, calibration and test-conditional Gaussian risk grids, with maximum
discrepancy $2.23\,10^{-16}$. At $p=.20$, simulated risk gaps differ from the
test-conditional exact expectation by at most $.00676$, with maximum background-
standardised discrepancy 1.17.

\paragraph{Interpretation and stopping decision.}
The existing mathematics remains valid. This bounded run demonstrates that its
fixed-geometry boundary survives a learned visual bottleneck in the declared
controlled setting. It is more than plotting the same formula twice: the colours
use unseen images, CNN codes and direct noise-draw error counts, and predictions
were frozen beforehand. The concept directions are nevertheless imposed, marks
are synthetic and corruption enters after the visual network. This does not
establish the boundary for natural concepts in a pretrained network, naturally
selected geometry, diffusion models or input corruption. One fixed pair of CNNs
does not establish training-seed generality or publication novelty.
Stop this experiment without selecting new backgrounds, epochs or thresholds.
All scripts, rendered images, final CNNs, histories, prediction registration,
raw codes/noise, risks and independent verification are under
\texttt{project1\_toy/visual\_detection\_boundary\_20261008/}.
All new storage is inside the assigned workspace on D:.
% END VISUAL DETECTION
'''
shutil.copyfile(O/'visual_boundary_heatmap.png',W/'research_notes/figures/visual_detection_boundary_20261008.png')
needle='\\chapter{Project 2: the correct meaning of the covariance recursion}';assert needle in s
source.write_text(s.replace(needle,section+'\n'+needle),encoding='utf-8')
with (W/'project1_toy/plan.md').open('a',encoding='utf-8') as q:
 q.write('\n\n## 2026-10-08: controlled visual bottleneck detection boundary\n\nExact toy formula already exists. New bounded CNN pair learns the imposed n5/m2 mono/pentagon code directly from semi-synthetic images, keeping fixed midpoint heads and Gaussian bottleneck noise. All new data/cache/tmp on D:. Train/cal/test backgrounds64/32/128, official test split held out;80epochs, same initialisation, no retry. Ideal prediction .17108537; calibration-only .16849808, hashes frozen before test. Held-out clean errors sharing .39495/mono .6; reversal bin .15-.175, both predictions inside; registered transfer criterion passes. Independent output/hash/split checks pass. Bootstrap whole backgrounds gives clean gap interval[-.207669,-.201681]; all root midpoints same bin, not zero uncertainty. This is controlled learned visual encoding of imposed codes, not natural monosemanticity, pixel-noise or diffusion transfer. No novelty claim. Full assumptions/derivation/results in Section8.45 and saved run folder. Bounded test complete.\n')
print('Integrated Section8.45')
