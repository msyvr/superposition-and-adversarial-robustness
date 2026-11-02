"""Append the fixed run without overwriting any earlier scientific claim."""
import json,shutil
from pathlib import Path
base=Path(__file__).parent; work=base.parents[1]; out=base/'outputs/within_network_v1'
r=json.loads((out/'results.json').read_text()); audit=json.loads((out/'independent_verification.json').read_text())
assert audit['saved_output_checks_passed']
target=work/'research_notes/volume2.tex'; original=target.read_text(encoding='utf-8')
marker='% BEGIN WITHIN NETWORK SHARING TEST'
if marker in original: raise RuntimeError('Already integrated; do not duplicate')
rows=[]
for i,sigma in enumerate(r['grid']):
 rows.append(f"{sigma:.2f} & {100*r['errors']['shared'][i]:.4f} & {100*r['errors']['selective'][i]:.4f} & {100*r['delta_selective_minus_shared'][i]:+.4f} & [{100*r['simultaneous_lower'][i]:+.4f}, {100*r['simultaneous_upper'][i]:+.4f}]\\\\")
decision=('A resolved clean-to-corrupted reversal is present under this operational comparison.' if r['resolved_reversal'] else
          'The registered clean-to-corrupted reversal criterion fails. This run does not establish the requested mono-versus-sharing boundary.')
section=r'''
% BEGIN WITHIN NETWORK SHARING TEST
\section{A fixed within-network comparison of class-selective and shared units}
\paragraph{The existing boundary and the real-model gap.}
The target remains the risk difference $\Delta=R_{\rm sharing}-R_{\rm mono}$.
In the reviewed two-independent-Bernoulli-feature model with importance weights $(1,1/2)$,
one scalar code of encoder energy one, tied ReLU reconstruction, clean-selected encoders
and frozen clean biases, put $p_c=(3-\sqrt5)/2$ and $\epsilon=p_c-p>0$.
The preceding full derivation gives, for $\sigma=t\epsilon^{3/2}$ and bounded $t$,
\[
\Delta=-C\epsilon^3+B\sigma^2+o(\epsilon^3),\qquad
C\simeq0.2870182162,\quad B\simeq0.07294901688,
\]
and the local crossing $\sigma_\times=1.983558479\epsilon^{3/2}[1+o(1)]$.
The constants are derived rather than fitted. Negative difference favors sharing;
positive difference favors mono. This is an asymptotic local reconstruction boundary
under Gaussian scalar-code noise, not an exact finite-noise classification boundary
or a permanent advantage at all larger noise levels. Calibration changes its coefficient.
The CL/NCL experiment does not identify this boundary because training methods differ
and coordinate purity is only a proxy for semantic storage.

\paragraph{Question and one fixed test.}
Use the existing frozen NCL ResNet-18 with its native projector. Select two disjoint
sets of 64 nondead output coordinates using training images only. For each coordinate,
take the largest 7\% of training activations with seeded label-independent tie breaking;
purity is the maximum class fraction in that set. The lowest 64 scores define
``shared'' units and the highest 64 define ``selective'' units. Fit identically specified
50-epoch clean probes using training-only standardization. Selection and probe files
are saved before corrupted evaluation. This changes the accessible feature subset,
not the backbone, input distribution, classifier architecture or fitting procedure.
It is a controlled operational comparison, not an intervention isolating ground-truth
monosemanticity: signal content, redundancy and activation distributions can differ.

\paragraph{Evaluation and stopping rule.}
Use the remaining 45 validation images per class, 4,500 in total, excluding the five
per class in the previous detailed diagnostic. The images were previously used for
clean validation, so this is a post-outcome follow-up rather than independent new TEST
confirmation. Evaluate eight shared Gaussian raw-pixel noise draws per image on
the fixed grid $0,.04,.08,.12$, without clipping. The two subsets have equal size;
equal clean accuracy is not assumed or engineered by searching subsets. Define
the empirical difference as selective minus shared classification error. A reversal
requires a simultaneous lower confidence bound above zero on clean data and an upper
bound below zero at a nonzero level. Use 2,000 paired within-class image bootstrap
draws and Bonferroni tails over four levels, conditional on the fitted network and probes.
Stop after this run; no threshold, subset size, seed or network search follows failure.

\begin{center}\small
\begin{tabular}{rrrrl}\toprule
$\sigma$ & Shared error (\%) & Selective error (\%) & Difference (points) & Conditional interval\\\midrule
'''+'\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{center}
\paragraph{Outcome.}
'''+decision+f" The training purity averages are {r['mean_purity']['shared']:.6f} and {r['mean_purity']['selective']:.6f}. "+f"There are {r['zero_rank_cutoffs']['shared']} and {r['zero_rank_cutoffs']['selective']} zero rank cutoffs respectively, so ranked prevalence does not imply matched positive firing rates. "+r'''
This result neither cancels the restricted toy theorem nor converts the earlier
CL/NCL crossover into a demonstrated mono--poly causal effect.

\begin{figure}[htbp]\centering
\includegraphics[width=\textwidth]{figures/within_network_curve_20261008.png}
\caption{Actual same-network unit-subset classification errors and selective-minus-shared
error differences. Positive favors shared units. Error bars are simultaneous conditional
image-bootstrap intervals. Connecting lines do not establish an intervening phase boundary.
Class selectivity is an operational proxy; the comparison does not identify causal monosemanticity.}
\end{figure}

\paragraph{Verification and record.}
Independent saved-output code checks split disjointness, disjoint subsets, the fixed
purity-ranking rule, every risk mean, all 2,000 bootstrap draws, intervals and stopping
decision. Unit activations, full and subset logits, probes, selection, training histories,
protocol, hashes and job log are retained under
\texttt{project1\_toy/real\_projected\_ncl\_20261008/outputs/within\_network\_v1/}.
No new ground-truth semantic theorem, quantitative native forecast, or publication
novelty claim is established by this operational run.
% END WITHIN NETWORK SHARING TEST
'''
needle='\\chapter{Project 2: the correct meaning of the covariance recursion}'
assert original.count(needle)==1
shutil.copyfile(out/'within_network_curve.png',work/'research_notes/figures/within_network_curve_20261008.png')
target.write_text(original.replace(needle,section+'\n'+needle),encoding='utf-8')
with (base/'RUN_STATUS.md').open('a',encoding='utf-8') as f:
 f.write('\n\n## Fixed within-network sharing follow-up\n\n'+decision+'\n\nRaw output and independent verification: outputs/within_network_v1/. No new subset or noise search.\n')
with (work/'project1_toy/plan.md').open('a',encoding='utf-8') as f:
 f.write('\n\n## 2026-10-08: fixed same-network semantic-sharing comparison\n\n'+decision+'\n\nThe exact restricted toy boundary remains as derived in the volume. Real operational subset results, including failures, are in real_projected_ncl_20261008/outputs/within_network_v1/. Class purity is a proxy, not semantic ground truth. No further setting search is authorized by this stopping decision.\n')
print(decision)
