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
- Harrison Margolin: _handle to add_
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

1. Code is merged by pull request, reviewed by one other team member before it merges; self approval is fine when a review would be delayed, or for code that others will not run or use. Reviewers: Ashlesha reviews Indranil's pull requests, Mahesh reviews Ashlesha's, and Indranil reviews Mahesh's; Track D's are reviewed by Ashlesha. The author requests the review and merges after approval. The reviewer checks the pull request against these conventions and the repo layout below. Before opening a pull request, run `uv run ruff check` and `uv run pytest`. There is no CI; the checks run locally.
2. Every task ends with its code and its results committed: the script or notebook that ran, and the small files recording what it produced. A result that exists only in Slack, on Kaggle or on a laptop is not done.
3. No file under `results/`, `states/`, or `checkpoints/`, and no weights, activations, or large arrays, is committed (gitignored). Large run outputs go to a private Kaggle dataset per track, and model checkpoints to the team's private Hugging Face repository; small summary files are committed beside the script that produced them. Every result has a machine-readable file (JSON or CSV); a figure or screenshot can sit beside it and does not replace it. A pull request contains only files its task produced.
4. Values the code runs on are kept in `config.toml`, read by every script through `iuha.config.load()`; it changes only by pull request, reviewed against the research doc.
5. `docs/prereg.md` is the preregistration. It is committed before the sweeps run, because the commit timestamp is the evidence of what was registered and when, and it is not edited after the freeze; a later change is a new dated section.

## Repo layout

- `src/iuha/`: shared code (risk formulas, measures, config loader)
- `scripts/`: runnable entry points, one folder per track or model set: `scripts/exact/` (Track A), `scripts/toy/` (Track B), `scripts/set_b/` (Track C), `scripts/set_a/` and `scripts/set_c/` (Track D). Within a folder, one subfolder per task, named by week and task (for example `scripts/set_b/week1_c2/`). `scripts/monosemanticity_experiment/` is Indranil's earlier code and small result files, imported from [niluiuc/monosemanticity_experiment](https://github.com/niluiuc/monosemanticity_experiment) (branch `nil-research`, commit `ec7349b1`); arrays, archives, and files over 1 MB stay in that repository and are listed in its `IMPORT_MANIFEST.md`
- `tests/`: `uv run pytest`; `test_reference_boundaries.py` recomputes the Overleaf's two-concept and five-concept crossings
- `docs/`: `github-from-zero.md`, `lit-review-how-to.md`, `prereg.md`
- `config.toml`: the one file of values

## Verification scripts

`scripts/verify_toy_derivations.py` recomputes every number in Sections 7 to 10 of the Overleaf (the source paper's two-feature theory), and `scripts/verify_project1_numbers.py` recomputes the pair and pentagon boundaries of Sections 13 to 21. Both were run on 9 October 2026 and every number matched.
