import json, shutil, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H=Path(__file__).resolve().parent
ROOT=H.parents[1]
rows=[]
fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
for seed in [20261030,20261031,20261032,20261033]:
    folder=ROOT/'project1_toy'/('visual_detection_boundary_20261008' if seed==20261030 else f'visual_boundary_seed_{seed}')
    o=folder/'run_v1'
    r=json.loads((o/'result.json').read_text())
    v=json.loads((o/'independent_verification.json').read_text())
    assert v['status']=='verified'
    hist={name:json.loads((o/f'{name}_history.json').read_text()) for name in ['sharing','mono']}
    diagnostic={name:dict(previous10=float(np.mean([x['loss'] for x in h[-20:-10]])),final10=float(np.mean([x['loss'] for x in h[-10:]]))) for name,h in hist.items()}
    if seed!=20261030:
        (folder/'TRAINING_DIAGNOSTIC.json').write_text(json.dumps(dict(status='post-run descriptive field; not a gate; frozen prediction untouched',values=diagnostic),indent=2))
    row=dict(seed=seed,clean_gap=r['clean_gap_p02'],calibration_root=r['prediction']['calibration_roots'][0],observed_bin=r['observed_crossing_brackets_p02'][0],passed=r['quantitative_transfer_passed'],verified=v['status'],formula_error=v['max_formula_discrepancy'],loss_error=v['max_loss_discrepancy'],result_sha256=hashlib.sha256((o/'result.json').read_bytes()).hexdigest(),source=str(folder.relative_to(ROOT)),final_window=diagnostic)
    rows.append(row)
    a=np.load(o/'test_results.npz');p=a['p'];s=a['sigma'];idx=int(np.argmin(abs(p-.2)))
    axes[0].plot(s,a['simulation_gap'][:,idx],label=str(seed))
    axes[1].plot(s,a['simulation_gap'][:,idx],label=str(seed))
for ax in axes:
    ax.axhline(0,color='gray',linewidth=1)
    ax.axvline(.17108536645544026,color='black',linestyle='--',label='Ideal prediction')
    ax.axvspan(.15,.175,color='gray',alpha=.15)
    ax.set(xlabel='Gaussian bottleneck noise sigma',ylabel='Sharing minus mono detection error')
axes[0].set(xlim=(0,.8),title='Same experiment, four training seeds')
axes[1].set(xlim=(.1,.225),ylim=(-.10,.10),title='Crossing region (grid spacing 0.025)')
axes[0].legend(fontsize=8)
fig.savefig(H/'seed_replication.png',dpi=180)
(H/'SUMMARY.json').write_text(json.dumps(dict(rows=rows,all_pass=all(r['passed'] for r in rows),limitation='Original plus three additional training seeds, same data and test noise. No independent dataset replication; imposed geometry, bottleneck noise.'),indent=2))
table='\n'.join(f"| {r['seed']} | {r['clean_gap']:.5f} | {r['calibration_root']:.8f} | 0.150-0.175 | pass |" for r in rows)
(H/'README.md').write_text('''# Fixed training-seed replication

Question: does the existing five-concept, two-dimensional detection boundary survive training initialisation and minibatch-order variability? Same registered images, targets, midpoint detectors, noise draws and success criterion. Exactly three additional seeds, fixed before running, no replacements. Each run has its own pre-run protocol. Changes: initialisation 20261031/32/33 and minibatch seed initialisation+5. Original initialisation 20261030 used minibatch 20261035.

| Initialisation | Clean risk gap | Calibration prediction | Observed crossing bin | Registered criterion |
|---|---:|---:|---|---|
'''+table+'''

All runs completed 80 epochs and passed all prerequisites. Predictions were frozen before constructing/scoring test images. Independent verify.py replays stored state/background/noise losses exactly; formula differences at most 2.22e-16. All final iterates retained. The ideal prediction is 0.17108536645544026. Bin midpoints are not exact roots. Bootstrap intervals quantify backgrounds conditional on each model pair, not independent datasets. Seed 20261032 has a bootstrap crossing midpoint interval [0.1625,0.178125]; other seeds [0.1625,0.1625], reflecting grid resolution.

The original runner omitted a promised descriptive training-window field. As with the original experiment, post-run TRAINING_DIAGNOSTIC.json records it without changing frozen predictions or gates. 80 epochs is not a stationarity certificate.

Reproduce: execute each seed folder's run.py using the D: storage launcher, in a fresh output folder, then verify.py. Each run preserves full original code, images, models, raw draws, predictions, hashes and results. summarize.py aggregates those files without altering them. Plot: p=0.2; negative is sharing better; positive is mono better; gray band is the observed bin; dashed black is the existing ideal formula.

Conclusion: this controlled result survives the three additional training seeds tested. Prescribed code geometry and post-encoder Gaussian noise remain essential scope limits. No natural semantic geometry, pixel corruption, diffusion transfer, optimal decoder or main-track acceptance is established.
''')
section=r'''
% BEGIN SEED REPLICATION 20261008
\section{Training-seed replication of the controlled visual boundary}
\paragraph{Question and fixed scope.}
Repeat the preceding controlled five-concept, two-dimensional CNN test
with three additional initialisation seeds fixed before any additional training.
All images, target dictionaries, detector thresholds, noise draws, training
hyperparameters, final-iterate rule and success criteria are unchanged.
Initialisation seeds are 20261031, 20261032 and 20261033; minibatch-order
seeds are the initialisation seed plus five. This tests training variability
on the same data, not independent dataset replication.

\begin{center}\begin{tabular}{rrrrl}
\hline
Seed & Clean gap & Calibration root & Crossing bin & Criterion\\\hline
'''+''.join(f"{r['seed']} & {r['clean_gap']:.5f} & {r['calibration_root']:.8f} & $[.150,.175]$ & pass\\\\\n" for r in rows)+r'''
\hline\end{tabular}\end{center}
The gap is summed sharing-minus-mono detection error over all five concepts
at activation probability $p=.2$. Negative favours sharing. All four pairs
complete 80 epochs and show a reversal in the same measured noise bin.
The ideal formula predicts $.1710853665$. Calibration predictions are frozen
before constructing and scoring held-out test images. Their agreement with
the measured bin does not estimate an exact observed root.

Independent replay of every saved state/background/noise error gives zero
discrepancy. Recomputed conditional Gaussian-risk grids differ by at most
$2.22\times10^{-16}$. Split integrity and prospective prediction hashes pass.
Bootstrap intervals remain conditional on each trained pair. The second
additional seed has a root-midpoint interval $[.1625,.178125]$; identical
midpoints for the other pairs reflect grid resolution, not zero uncertainty.

\paragraph{Recording and interpretation.}
The runner's omitted descriptive final-window training statistic is retained
in a separate post-run diagnostic, without editing frozen predictions or
changing gates. Completing 80 epochs is not a stationarity certificate.
All additional runs are retained; none is replaced or chosen by test results.
The controlled image-to-code result survives the additional training seeds
tested. The geometry is still taught, and noise is still added at the
bottleneck. Naturally selected semantic geometry and pixel-corruption
robustness are not established.

\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{figures/seed_replication.png}
\caption{Held-out detection risk gaps at $p=.2$ across four training seeds.
The right panel enlarges the crossing. Negative favours sharing; positive
favours mono. The dashed line is the ideal prediction and the shaded band
the observed crossing bin. Curves share backgrounds and noise draws.}
\end{figure}

\subsection{Focused novelty assessment of the completed result}
The qualitative claim that sharing can win on clean data and lose under
noise is already present in Zhang et al., \emph{Beyond Interpretability}
(ICLR 2025), Section 4.2. Its two-feature theory uses continuous-amplitude
argmax labels and a linear-separability criterion, unlike the fixed
Bernoulli concept-detection loss used here.
\url{https://arxiv.org/html/2410.21331v1}.

Elhage et al., \emph{Toy Models of Superposition} (2022), already study
storage phase changes, antipodal pairs and pentagonal geometry.
\url{https://transformer-circuits.pub/2022/toy_model/index.html}.
Neither the existence of a phase diagram nor pentagonal storage is new.
Chen et al., \emph{Dynamical versus Bayesian Phase Transitions in a Toy
Model of Superposition}, analyse geometry/learning phase transitions,
not this fixed-code test-noise comparison.
\url{https://arxiv.org/html/2310.06301}.

Marshall and Kirchner analyse neural coding and noise/redundancy tradeoffs
using coding theory, including dropout. Their noise model and information
criterion differ from the present Gaussian concept-detection comparison.
\url{https://arxiv.org/html/2401.17975}.
Gadzinski, \emph{On Bitrates of Very Sparse Superposition Codes}, already
uses matched-filter threshold decoding, crosstalk and Gaussian approximations.
\url{https://cgad.ski/math/bitrate_paper.pdf}.
Gaussian tails and finite-state conditioning are standard calculation tools;
they must not be presented as new general decoding theory.

Vompa, \emph{High-probability guarantees for linear accessibility in feature
superposition} (September 2026), treats noisy matched-filter recovery,
active/inactive errors and random-dictionary dimension bounds.
\url{https://arxiv.org/html/2609.09556v2}.
This overlaps the decoding framework but uses random-dictionary recovery
guarantees rather than a fixed pentagon-versus-omission risk equality.
Prieto et al. study how correlation changes feature geometry;
\url{https://arxiv.org/html/2603.09972}.
Bereska et al. quantify superposition and task/capacity-dependent responses
to adversarial training, a different corruption and empirical question;
\url{https://arxiv.org/html/2512.13568}.

\paragraph{Assessment and stopping decision.}
The focused comparison did not locate the exact combination of a
budget-matched finite-dictionary detection boundary and prospective
controlled visual validation reported here. This is not an exhaustive
novelty certificate. The defensible candidate contribution is the specified
quantitative comparison and validation, not a new phenomenon, a generally
optimal boundary, or a novel Gaussian-tail formula. The four-seed controlled
study is complete. Its novelty and breadth are not yet sufficient evidence
to declare a strong ICML main-track contribution. Assemble the existing
claims for assessment before launching any further experimental scope.
% END SEED REPLICATION 20261008
'''
for path,marker in [(ROOT/'research_notes/volume2.tex',r'\section{Reproduction programs for the five-concept and visual experiments}'),(ROOT/'output/overleaf/monosemanticity_notes/main.tex',r'\section{Complete reproduction programs}')]:
    s=path.read_text(encoding='utf-8')
    assert '% BEGIN SEED REPLICATION 20261008' not in s
    if marker not in s:
        # Research notes use a chapter for their reproduction section.
        positions=[i for i in range(len(s)) if s.startswith(r'\section{',i)]
        marker=r'\end{document}'
    s=s.replace(marker,section+'\n'+marker,1)
    path.write_text(s,encoding='utf-8')
    shutil.copyfile(H/'seed_replication.png',path.parent/'figures/seed_replication.png')
with (ROOT/'project1_toy/plan.md').open('a',encoding='utf-8') as f:
    f.write('\n\n## 2026-10-08: fixed visual training-seed replication and focused novelty check\n\nOriginal plus three pre-specified additional seeds all pass; all observed p=.2 crossings [.150,.175], ideal .17108537, calibration .16753-.17057. Independent raw replay exact and Gaussian grid difference <=2.22e-16. Same data/noise, imposed geometry, bottleneck corruption; no natural concept/pixel transfer claim. Controlled study complete. Novelty check confirms qualitative reversal/phase changes and Gaussian matched-filter decoding precedents; precise budget-matched comparison plus prospective controlled visual validation is the candidate contribution, not a certified first or established main-track result. Stop extra seed runs; assemble existing scientific claims before expanding. See visual_seed_replication_20261008/README.md and NOVELTY.md.\n')
