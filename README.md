# Team iuha: Algoverse Fall 2026

Project: **Superposition and robustness** (working title; the paper's title is set once the team chooses between the two plans in the research doc).

A layer with fewer dimensions than concepts stores several concepts per direction. Elhage et al. (2022) showed this reduces error when concepts are rarely active; under noise it should cost. Indranil's derivations give the exact boundary at which sharing stops reducing error, for codes chosen in advance, and show that the answer depends on how the two codes being compared are given the same resources. The project maps that boundary in codes that training selects, and tests, on both published groups' own models, why two published measures of superposition disagree about whether adversarial training reduces it.

## Links

- Research doc: _to add_
- Overleaf (Indranil's derivations and reading notes): _to add_
- Slack channel: _to add_

## Team

- Monica (mentor): [@msyvr](https://github.com/msyvr)
- Indranil: _handle to add_
- Umamaheswar Edara: _handle to add_
- Ashlesha Chaudhari: _handle to add_

## Meetings

_To add._

## Setup (once)

New to git and the terminal? Start with `docs/github-from-zero.md`.

Install [uv](https://docs.astral.sh/uv/) if you do not have it, then:

```
gh repo clone msyvr/iuha
cd iuha
uv sync
uv run pytest
```

`uv sync` creates `.venv` with the exact locked versions in `uv.lock`, so everyone runs the same thing. Use uv for everything: to add a dependency, `uv add <package>`, and commit `pyproject.toml` and `uv.lock` together. Run anything with `uv run <command>`, for example `uv run python scripts/verify_project1_numbers.py`.

## Working conventions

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

## Repo layout

- `src/iuha/`: shared code (risk formulas, measures, config loader)
- `src/iuha/toy/`: the toy model of Gorton and Lewis (2025), Section 3. Its training and metric code is copied from [Brokttv/Robustness-Superposition-causality](https://github.com/Brokttv/Robustness-Superposition-causality) (MIT license, commit `26fadfa8`), with the license notice kept at the top of each copied file; `src/iuha/toy/__init__.py` lists every change made to it. The [fpernice-google/superposition-adversarial-toy](https://github.com/fpernice-google/superposition-adversarial-toy) reproduction has no license, so its code is read and never copied
- `scripts/`: runnable entry points, one folder per track or model set: `scripts/exact/` (Track A), `scripts/toy/` (Track B), `scripts/set_b/` and `scripts/set_a/` (Track C), and `scripts/set_c/` (set (c)). Within a folder, one subfolder per task, named by week and task (for example `scripts/set_b/week1_c2/`). `scripts/monosemanticity_experiment/` is Indranil's earlier code and small result files, imported from [niluiuc/monosemanticity_experiment](https://github.com/niluiuc/monosemanticity_experiment) (branch `nil-research`, commit `ec7349b1`); arrays, archives, and files over 1 MB stay in that repository and are listed in its `IMPORT_MANIFEST.md`
- `tests/`: `uv run pytest`; `test_reference_boundaries.py` recomputes the Overleaf's two-concept and five-concept crossings
- `docs/`: `github-from-zero.md`, `lit-review-how-to.md`, `prereg.md`
- `config.toml`: the one file of values

**Where new work goes, and why.** Each task gets its own folder, named by week and task, inside its track's folder: `scripts/exact/` (Track A), `scripts/toy/` (Track B), `scripts/set_b/` and `scripts/set_a/` (Track C), and `scripts/set_c/` (set (c)); for example `scripts/exact/week1_a1/` and `scripts/set_b/week1_c2/`. By week 10 there would be 60 to 80 task folders in one directory; grouping them by track keeps each part of the project together across all ten weeks, so any number in the paper can be traced to its script. New work never goes under `scripts/monosemanticity_experiment/`, for two reasons. It is the import of Indranil's earlier repository, and its manifest (`IMPORT_MANIFEST.md`) records exactly what came over, so new work there would blur what is archive and what is this project. And its `project1_toy` folder names Indranil's earlier toy-model project, which would describe this project's real-network work wrongly.

## Verification scripts

`scripts/verify_toy_derivations.py` recomputes every number in Sections 7 to 10 of the Overleaf (the source paper's two-feature theory), and `scripts/verify_project1_numbers.py` recomputes the pair and pentagon boundaries of Sections 13 to 21. Both were run on October 9, 2026 and every number matched.
