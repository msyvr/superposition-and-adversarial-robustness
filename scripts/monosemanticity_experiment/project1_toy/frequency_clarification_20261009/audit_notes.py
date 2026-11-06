"""Focused PDF/source audit repairs; original experiments remain unchanged."""
from pathlib import Path
import shutil
R=Path(__file__).resolve().parents[2];p=R/'output/overleaf/monosemanticity_notes/main.tex'
s=p.read_text(encoding='utf8');shutil.copy(p,R/'tmp/notes_audit_20261009/main_before_audit.tex')
s=s.replace('The research extension and experimental continuation occupy Sections 13--21.','The research extension and experimental continuation occupy Sections 13--26.')
s=s.replace("src=Path('C:/Users/indra/.cache/monosemanticity_vision_20261006/data/cifar-10-batches-py')", "src=Path('D:/Study/PHD UIUC/LLM project/algoverse/cache/visual_boundary_data/cifar-10-batches-py')")
marker=r'\subsection{Task-label-trained visual result and its frequency interpretation}'
assert marker in s
addition=r'''
\subsection{Completed training-frequency toy study and learned-code visual transfer}
\paragraph{Separately trained toy codes, not a fixed-model frequency shift.}
The subsequent scarce-width toy study uses six training frequencies,
$0.10,0.20,0.35,0.50,0.65,0.80$, and three starts at each. Its initial batch
had post-calibration joint-gradient failures. A separately registered repair
jointly optimized geometry and finite detectors on those same 18 starts,
without adding favorable restarts. All 18 repaired codes pass the local
joint-gradient and calibration-gain diagnostics; maximum projected gradient
is $1.46\times10^{-6}$. This is numerical local convergence, not global
optimality. All retain a clean advantage under the reported unfavorable-tie
sensitivity envelope. Fifteen reverse on the noise grid; the three $p=0.50$
cases do not reverse through $\sigma=1.5$. At $p=0.20$, first crossing
brackets are [0.250,0.275], [0.100,0.125] and [0.125,0.150], depending on
start. Hence there is a coarse separately trained frequency map, but no
single boundary independent of the selected geometry. Thresholds remain
frozen under test noise; omitted mono outputs use their training-prior
constants. This study is distinct from the earlier three fixed-$0.20$
codes above. All original and repaired records remain available in
\path{project1_toy/learned_frequency_boundary_20261009/}, particularly
\path{RECOVERY_RESULTS.md} and \path{recovery_v2/}.

\paragraph{Three learned toy geometries transferred to CNN code targets.}
A later controlled visual study transfers all three repaired $p=0.20$
dictionaries into CNNs by supervised code targets. It does not let the
CNNs choose geometry from task labels. Four networks (three shared targets
and one common mono target) complete the fixed 80-epoch protocol; training
and evaluation frequencies are $0.20$. Predictions precede held-out scoring.
\begin{center}\small\begin{tabular}{rrrr}\toprule
Start & Ideal crossing & Calibration crossing & Observed bracket\\\midrule
0 & 0.258800 & 0.258485 & [0.255,0.260]\\
1 & 0.113987 & 0.104482 & [0.105,0.110]\\
2 & 0.128912 & 0.127523 & [0.120,0.125]\\\bottomrule
\end{tabular}\end{center}
All three ideal crossing predictions pass the registered $0.025$ absolute
midpoint tolerance. Starts 1 and 2 nevertheless have ideal roots outside
their fine observed brackets; this is approximate agreement, not exact
fine-grid coincidence. The predicted ordering survives the conditional
background bootstrap. Hashes, split exclusions, Gaussian calculations,
raw losses and bootstrap replay pass. This result remains synthetic
concepts with imposed code targets and bottleneck noise. It is distinct
from the task-label-trained encoder below, which removes code targets.
Full records and protocol:
\path{project1_toy/visual_learned_boundaries_20261009/}.

'''
s=s.replace(marker,addition+marker,1)
s=s.replace('The numerical demonstrations include exact calculations, CPU simulations and a controlled image-CNN experiment.', 'The numerical demonstrations include exact calculations, CPU simulations and controlled image-CNN experiments.')
p.write_text(s,encoding='utf8')
report='''# Research-notes PDF audit, 2026-10-09

Read the compiled 91-page PDF and editable source, reviewed all-page layout contact sheets, inspected the Project 1 risk derivations, and compared new tables with the saved results and independent verification records. This is a focused consistency/math review, not a fresh independent derivation of every result in the 91-page course or an exhaustive novelty certification.

Confirmed: training and evaluation probabilities are separated; homogeneous independence is explicit; the heterogeneous probability formula is the correct law of total expectation; pair Gaussian tails/clean inequalities and the Bernstein derivation are consistent under stated assumptions; recent crossing values/full-curve failures match saved records; mono readout restriction is explicitly distinguished from encoder monosemanticity; conditional calibration prediction is not sold as a universal p-only law; noise is at the bottleneck, not ordinary pixels; one initialization and reused .20 model are disclosed. The old .20 test bracket [.315,.320] and fresh-test bracket [.320,.325] refer to different held-out backgrounds/draws and are not contradictions.

Issues repaired: (1) stale section guide 13--21 updated to 13--26; (2) two executable visual-code listings routed from obsolete C: cache to existing D: CIFAR cache; (3) the six-frequency toy recovery and three learned-code visual transfers had only partial mentions, leaving the progression table incomplete. Added their actual statuses/numbers and distinguished them from the original detection codes and direct task-label CNNs; (4) rerun LaTeX until stale appendix bookmarks/cross references settle. Frozen experimental sources, results, hashes and all claude_agent files are unchanged.

Unresolved scientific limits, not editorial mistakes: controls restrict decoder families; infinite-noise reversal is partly structural; calibration predictors condition on measured margins, not predicted geometry from prevalence; heterogeneous five-feature CNN training not tested; no ordinary pixel-noise claim; no universal/optimal learned phase diagram or publication guarantee. These are retained visibly.
'''
(R/'tmp/notes_audit_20261009/REPORT.md').write_text(report,encoding='utf8')
print('Repaired notes inconsistencies without changing experimental records.')
