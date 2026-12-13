# Superposition and Adversarial Robustness Under Controlled Scale

Code and result files for the paper of that title by Indranil Das, Ashlesha Chaudhari, Umamaheswar Edara and Monica Spisar ([arXiv:2612.00222](https://arxiv.org/abs/2612.00222)).

Two published measures disagree on how adversarial training affects superposition: one finds that it falls, the other that it rises. Adversarial training changes the size of weights and activations, and the weight measures and the effective count respond to size by construction, so the paper tests the role of scale with a global rescale of activations to a common norm and a preregistered decision rule. In Gorton and Lewis's toy model, a weight penalty that shrinks the weights as much as adversarial training does is at least as robust, so the fall of both weight measures is a scale artifact. On twenty CIFAR-10 ResNet-18s, the effective feature count still rises under the rescale, and the normalized TopK error also rises, opposite to its published fall.

The preregistration is `docs/prereg.md`, frozen at commit `a0564d7` (October 30, 2026, pull request #13); later changes are dated sections in the same file.

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

```
git clone https://github.com/msyvr/superposition-and-adversarial-robustness.git
cd superposition-and-adversarial-robustness
uv sync
uv run pytest
```

`uv sync` installs the exact versions locked in `uv.lock`. Run any script with `uv run python <script>`. Model checkpoints are not in the repository; the trained CIFAR-10 checkpoints will be released on Hugging Face, and the released ImageNet models come from Salman et al. (2020).

## Results in the paper and their files

Each result's code sits beside its result files; the pull request that added them has the review discussion.

| Result | Pull request | Files |
|---|---|---|
| Toy model: the weight-penalty arm matched on FPD is at least as robust as adversarial training (Figure 3) | #26 | `scripts/toy/week3_b9/` (`outcome_fpd.json`, `outcome_interference.json`) |
| CIFAR-10 ResNet-18s, five runs: the effective count's rise remains under the rescale; the TopK error rises (Figure 4) | #69, rechecked in #73 | `scripts/set_b/week5_c5/c4_primary_t4x5_ref.json`, `c4_values_t4x5_ref.csv`; `scripts/set_b/week4_b2/b2_recheck_ncsa_ref.json` |
| The count's response to a fixed penalty, and the calibration of scale's share | #33, #36 | `scripts/set_b/week3_c4/p5_counts.md`; `scripts/set_b/week4_c3/c3_calibration.md` |
| The count's rise as a change in spread (mean removal) | #65 | `scripts/exact/week5_a5/results_20/mean_removed_slopes.json` |
| The TopK error's convergence | #52, #72 | `scripts/set_b/week4_b2/README.md`; `scripts/set_b/week5_b2/b2_x2_late_decline.md`, `b2_x2_topk_refit.md` |
| ImageNet ResNet-50s (Figure 5) | #53, #54, #67 | `scripts/set_a/week3_c6/set_a_c6_resnet50.json`; `scripts/set_a/week3_c7/set_a_c7_resnet50.json`; `scripts/set_a/week5_b2/b2_set_a_late_decline.json` |
| ImageNet ResNet-18s, preliminary (Figure 5) | #78 | `scripts/set_a/week5_resnet18/outcome.json` |
| Training-platform control | #64 | `scripts/set_b/week4_c4/c4_primary_ncsa_ref.json` |
| Penalty-form sensitivity | #50 | `scripts/exact/week4_a8_full/results/a8_full_c4.json` |
| Robustness readouts | #57, #71 | `scripts/set_b/week5_c1/noise_accuracy.json`; `scripts/set_a/week5_c3/set_a_robustness_resnet50.json` |
| Figures 1, 2 and 5 | #84 | `scripts/paper/` |
| Figure 4 | #83 | `scripts/set_b/week6_c1/figures.py` |
| Figures 4 and 5 as redrawn for arXiv v2, and the three appendix figures | #95 | `scripts/paper/arxiv_v2_figures.py`; `paper-figures/arxiv-v2/` |
| arXiv v2's exploratory checks: the count's slopes on clean inputs alone, and an interval for the share of the slope the rescale removes | #97 | `scripts/set_b/clean_input/clean_input_slopes.json`; `scripts/set_b/share_interval/share_interval.json` |

The measures are in `src/iuha/measures/` and the registered decision rule in `src/iuha/decision.py`.

## Authors

Indranil Das, Ashlesha Chaudhari and Umamaheswar Edara contributed equally; Monica Spisar supervised the research.

## Repository layout

- `src/iuha/`: shared code (risk formulas, measures, config loader)
- `src/iuha/toy/`: the toy model of Gorton and Lewis (2025), Section 3. Its training and metric code is copied from [Brokttv/Robustness-Superposition-causality](https://github.com/Brokttv/Robustness-Superposition-causality) (MIT license, commit `26fadfa8`), with the license notice kept at the top of each copied file; `src/iuha/toy/__init__.py` lists every change made to it. The [fpernice-google/superposition-adversarial-toy](https://github.com/fpernice-google/superposition-adversarial-toy) reproduction has no license, so its code is read and never copied
- `scripts/`: runnable entry points, one folder per track or model set: `scripts/exact/` (Track A), `scripts/toy/` (Track B), `scripts/set_b/` and `scripts/set_a/` (Track C), and `scripts/set_c/` (set (c)). Within a folder, one subfolder per task, named by week and task (for example `scripts/set_b/week1_c2/`).
- `tests/`: `uv run pytest`; `test_reference_boundaries.py` recomputes the two-concept and five-concept crossings in Indranil Das's derivation notes
- `docs/`: `prereg.md` (the preregistration), `claims.md` (claims mapped to committed results) and `literature-check.md` (the prior-work search)
- `config.toml`: the one file of values

**Where new work goes, and why.** Each task gets its own folder, named by week and task, inside its track's folder: `scripts/exact/` (Track A), `scripts/toy/` (Track B), `scripts/set_b/` and `scripts/set_a/` (Track C), and `scripts/set_c/` (set (c)); for example `scripts/exact/week1_a1/` and `scripts/set_b/week1_c2/`. By week 10 there would be 60 to 80 task folders in one directory; grouping them by track keeps each part of the project together across all ten weeks, so any number in the paper can be traced to its script.

Indranil Das's earlier code, from which the project started, is in [niluiuc/monosemanticity_experiment](https://github.com/niluiuc/monosemanticity_experiment).

## Development conventions

1. Code is merged by pull request. The mentor reviews every pull request and posts comments. One teammate is also tagged as reviewer (Ashlesha for Indranil's, Mahesh for Ashlesha's, Indranil for Mahesh's) and has one day to look before the author can merge; teammates still read anything they are tagged on after that. The author merges once the mentor's comments are addressed and the teammate has approved or the day has passed. Reviews check the pull request against these conventions and the repo layout below. Before opening a pull request, run `uv run ruff check` and `uv run pytest`. There is no CI; the checks run locally.
2. Every task ends with its code and its results committed: the script or notebook that ran, and the small files recording what it produced. A result that exists only in Slack, on Kaggle or on a laptop is not done.
3. No file under `results/`, `states/`, or `checkpoints/`, and no weights, activations, or large arrays, is committed (gitignored). Large run outputs go to a private Kaggle dataset per track, and model checkpoints to the team's private Hugging Face organization, where each track keeps its checkpoints in a repository it creates (members have the contributor role: they read and download every repository and write to their own); small summary files are committed beside the script that produced them. Every result has a machine-readable file (JSON or CSV); a figure or screenshot can sit beside it and does not replace it. A pull request contains only files its task produced.
4. Values the code runs on are kept in `config.toml`, read by every script through `iuha.config.load()`; it changes only by pull request, reviewed against the research doc.
5. `docs/prereg.md` is the preregistration. It is committed before the sweeps run, because the commit timestamp is the evidence of what was registered and when, and it is not edited after the freeze; a later change is a new dated section.
6. Everything written in the repo (docs, READMEs, code comments, commit messages, and pull requests) uses US English: US spelling ("analyze," "labeled") and month-first dates ("November 2, 2026").
7. AI agents (Claude Code or any other) can write code, open pull requests, push to their owner's branches, and reply to reviews. They never merge a pull request and never push to `main`; their owner merges, by hand, once item 1's conditions are met. Further:
   - A pull request with changes requested is merged only after the reviewer who requested them approves it or says the changes are addressed.
   - Code that computes a registered measure or result (`src/iuha/measures/`, `decision.py`), `config.toml`, and `docs/prereg.md` are merged only after the mentor approves.
   - Anything an agent posts in a pull request or in Slack says so at the start (for example, "From my agent: …"), and its owner checks any claim it makes about the repo (that commits are pushed, tests pass, a result exists) before it is posted.
   - A pull request merged without meeting these conditions is reviewed after the fact, any fix comes in a follow-up pull request, and no result computed with its code is used until that review is done.

## Verification scripts

`scripts/verify_toy_derivations.py` recomputes every number in Sections 7 to 10 of Indranil Das's derivation notes (the source paper's two-feature theory), and `scripts/verify_project1_numbers.py` recomputes the pair and pentagon boundaries of Sections 13 to 21. Both were run on October 9, 2026 and every number matched.
