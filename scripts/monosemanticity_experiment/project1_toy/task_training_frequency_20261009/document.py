"""Append the bounded matched-frequency results to editable research sources."""
from pathlib import Path
import json,shutil
H=Path(__file__).resolve().parent;R=H.parents[1];O=H/'run_v1'
v=json.loads((O/'verification.json').read_text());assert v['bootstrap_replay']
tex=r'''
\subsection{Separately trained visual encoders at matched concept frequencies}
\label{sec:matched-training-frequency}
\textbf{Question and connection to the risk boundary.} Earlier visual heatmaps
held the trained encoder fixed at $p_{\rm train}=0.20$ and varied
$p_{\rm eval}$ by changing the probabilities of the 32 binary concept states.
Those experiments measure a frequency shift after training. Here we instead
train separate shared and mono-control encoders at three training frequencies,
then score each pair at $p_{\rm eval}=p_{\rm train}$. The same conditional
Gaussian risk identity predicts each noise curve from its own calibration
margins. Thus geometry and state probabilities both change across the three
comparisons. This is three discrete training conditions, not a dense learned
phase diagram or a universal formula depending only on $p$ and $\sigma$.

\textbf{Design fixed before the new runs.} Five independently active visual
concepts share a common activation probability in each condition: $0.10$,
$0.20$, or $0.40$. The bottleneck has dimension two. The previously completed
$0.20$ weights are reused unchanged; four additional CNNs are trained at
$0.10$ and $0.40$. The development backgrounds, initialization, minibatch seed,
architecture, 80-epoch Adam training, task-label loss and detector families
match the preceding task-trained experiment. No target code coordinates or
training noise are imposed. Shared readouts learn five unit directions and
thresholds; mono controls read two coordinates and always declare the other
three concepts absent. This readout restriction is not a certificate that the
encoder itself is monosemantic. Each encoder is centered and scaled to weighted
training signal energy two, using its own training frequency. This is not a
dictionary Frobenius-energy constraint.

Calibration curves and crossing predictions are saved and hashed before
rendering or scoring a fresh common set of 128 held-out backgrounds, excluded
from three earlier test sets. All 32 states are rendered on each background.
Six models share 16 Gaussian noise draws per state and background on the
unchanged 124-point code-noise grid through $\sigma=1.5$. No decoder is tuned
on test results. The crossing criterion is a clean shared advantage and a
predicted crossing within $0.025$ of the simulated crossing bracket midpoint;
the supporting full-curve tolerance is $0.03$ summed concept errors. These
tolerances are declared in the protocol. Bootstrap intervals use 512 paired
background resamples; they do not quantify initialization uncertainty.

\begin{center}\small
\begin{tabular}{llll}
\toprule
$p_{\rm train}=p_{\rm eval}$ & Clean risk: shared / mono & Calibration crossing & Test bracket\\
\midrule
0.10 & 0.114595 / 0.300000 & 0.469476 & [0.450,0.475]\\
0.20 & 0.331480 / 0.600000 & 0.321642 & [0.320,0.325]\\
0.40 & 0.961400 / 1.200000 & 0.228357 & [0.225,0.230]\\
\bottomrule
\end{tabular}\end{center}

\textbf{Numerical outcomes, including the failed approximation.} Calibration
crossing errors against bracket midpoints are respectively $0.006976$,
$0.000858$ and $0.000857$; all three pass. Maximum calibration full-curve
errors are $0.023788$, $0.012354$ and $0.009452$; all three pass the supporting
tolerance. The training-only additive approximation predicts crossings
$0.470686$, $0.309517$ and $0.229197$, which also pass crossing tolerance.
However its maximum full-curve errors are $0.020700$, $0.153333$ and $0.012772$:
the $0.20$ curve fails substantially. A crossing match therefore does not
validate the full additive toy description. Conditional bootstrap midpoint
intervals are [0.4625,0.4875], [0.3175,0.3325] and [0.2225,0.2325]. All 512
resamples resolve each crossing. Intervals use grid midpoints rather than
continuous root estimates; the $0.10$ interval reflects its coarser grid.

\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{FREQUENCYFIGURE}
\caption{Three separately trained model pairs, each tested at its own training
frequency. Horizontal axis: Gaussian bottleneck-noise standard deviation.
Vertical axis: shared minus mono summed detection errors. Negative favors
sharing; positive favors the mono control. Black: prediction from frozen
calibration margins. Dashed green: additive approximation fitted on training
codes. Points: held-out simulation. The $0.20$ green curve fails the full-curve
criterion even though its crossing is close.}
\end{figure}

\textbf{Verification and interpretation.} Independent code reconstructs all
six CNNs from saved weights and reproduces test codes exactly, replays every
stored noisy loss exactly, and checks the Gaussian predictions, frozen hashes,
prediction timing, split exclusions, normalization energies and bootstrap
indices/results. Across these three runs, more frequent training concepts
correspond to a lower observed crossover noise. This ordering was not assumed
in advance and has only one initialization. The reused $0.20$ weights and
earlier result were known; this is a bounded follow-up, not an independently
conceived confirmatory study. The three tests use synthetic visual concepts,
constrained readouts and code noise. They establish neither robustness to
ordinary pixel corruption nor a causal effect of monosemanticity. In particular,
at extreme noise five finite shared detectors approach risk $2.5$, whereas
two mono detectors and three absent outputs approach $1+3p$; reversal existence
is partly built into the comparator. The finite-noise prediction and its
measured accuracy are the informative outcomes here. Unequal feature
probabilities $p_i$ are supported by the preceding risk weighting derivation,
but have not been experimentally tested. Stop after these three frequencies;
do not fill a heatmap by pretending untrained frequencies were separately
trained. Full code, fixed protocol, snapshots, raw arrays, weights and audit:
\path{project1_toy/task_training_frequency_20261009/}.
'''
(H/'section.tex').write_text(tex,encoding='utf8')
sources=[(R/'research_notes/volume2.tex',r'\chapter{Project 2: the correct meaning of the covariance recursion}',r'../project1_toy/task_training_frequency_20261009/run_v1/matched_training_frequencies.png'),
 (R/'output/overleaf/monosemanticity_notes/main.tex',r'\section{',r'figures/matched_training_frequencies.png')]
for source,marker,figure in sources:
    s=source.read_text(encoding='utf8');assert r'\label{sec:matched-training-frequency}' not in s
    shutil.copy(source,H/(source.parent.name+'_before_matched.tex'))
    if source.name=='volume2.tex':assert marker in s;s=s.replace(marker,tex.replace('FREQUENCYFIGURE',figure)+'\n'+marker,1)
    else:
        # Give the new experiment its own section before reference end matter.
        marker=r'\section{References}';assert marker in s
        addition=tex.replace(r'\subsection{Separately trained visual encoders at matched concept frequencies}',r'\section{Separately trained visual encoders at matched concept frequencies}')
        s=s.replace(marker,addition.replace('FREQUENCYFIGURE',figure)+'\n'+marker,1)
        shutil.copy(O/'matched_training_frequencies.png',source.parent/'figures/matched_training_frequencies.png')
    source.write_text(s,encoding='utf8')
readme='''# Matched training and evaluation frequencies\n\nQuestion: does the task-trained visual boundary change when training frequency changes, rather than only reweighting a fixed encoder at test time? Protocol was written before four new networks were trained. Five independent concepts have the SAME probability within each condition. n=5,m=2. Three conditions .10/.20/.40, matched p_eval=p_train; .20 weights reused. One initialization, identical development sets, fresh common test backgrounds.\n\nCalibration crossing predictions pass at all three conditions. Predicted roots .469476/.321642/.228357 versus observed brackets [.450,.475]/[.320,.325]/[.225,.230]. Full calibration curves also pass .03 tolerance. Training-only additive approximation FAILS its full-curve criterion at .20 (error .153333); .10/.40 pass. Conditional bootstrap intervals and all outcomes are in run_v1/results.json. The ordering is a numerical observation, not a universal law. Comparator structure partly guarantees a high-noise reversal. This is synthetic marks and bottleneck noise, not ordinary image-corruption robustness or an isolated causal monosemanticity effect. Unequal p_i NOT run.\n\nReproduce under workspace storage: `./run_with_workspace_storage.ps1 -Python D:/iaifi_env/Scripts/python.exe -Script project1_toy/task_training_frequency_20261009/run.py`. Runner refuses to overwrite run_v1; copy the folder and choose a fresh output name for replication. Verify existing records with the same command pointing to verify.py. All six weights, preprocessing specs, raw losses, Gaussian draws, frozen predictions, source snapshots and independent verification are in run_v1/. Original experiment archives remain unchanged.\n'''
(H/'README.md').write_text(readme,encoding='utf8')
(H/'TEACHER_REVIEW.md').write_text('''# Proof, interpretation and stopping review\n\nNo new theorem: reuse finite-state conditional Gaussian risk and independent state probabilities. Actual head norms retained. Unequal prevalence extension is standard probability weighting, separately fully derived in notes; experimental conditions homogeneous. Prediction validates calibration-margin transfer between backgrounds, not derivation of learned geometry from p. All hashes/timing/splits/model inference/raw losses and bootstrap reproduced independently. Three frequencies do not constitute a dense learned phase diagram. Mono control is a restricted readout; cannot certify encoder monosemanticity. Extreme-noise difference is partly structural. Additive .20 full-curve failure retained. One initialization; reused .20 known outcome; conditional background intervals cannot establish seed robustness. Paper-critical remaining gap is generality of this controlled comparison; no extra experiment is authorized by this review. Stop after documenting these bounded conditions.\n''',encoding='utf8')
with (R/'project1_toy/plan.md').open('a',encoding='utf8') as f:f.write('\n\n## 2026-10-09: matched training frequencies completed\n\n'+readme.split('\n\n')[1]+'\n\n'+readme.split('\n\n')[2]+'\nIndependent verification completed. Notes and derivation source updated. Stop this bounded run.\n')
print('Matched-frequency results documented, including failed additive curve.')
