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

1. Code lands by pull request, reviewed by one other team member before it merges; self approval is fine when a review would be delayed, or for code that others will not run or use. Before opening a pull request, run `uv run ruff check` and `uv run pytest`. There is no CI; the checks run locally.
2. Every task ends with its code and its results committed: the script or notebook that ran, and the small files recording what it produced. A result that exists only in Slack, on Kaggle or on a laptop is not done.
3. No file under `results/`, `states/`, or `checkpoints/`, and no weights, activations, or large arrays, is committed (gitignored). Large run outputs go to a private Kaggle dataset per track; small summary files (JSON, CSV, and figures) are committed beside the script that produced them.
4. Values the code runs on are kept in `config.toml`, read by every script through `iuha.config.load()`; it changes only by pull request, reviewed against the research doc.
5. `docs/prereg.md` is the preregistration. It is committed before the sweeps run, because the commit timestamp is the evidence of what was registered and when, and it is not edited after the freeze; a later change is a new dated section.

## Repo layout

- `src/iuha/`: shared code (risk formulas, measures, config loader)
- `src/iuha/toy/`: the toy model of Gorton and Lewis (2025), Section 3. Its training and metric code is copied from [Brokttv/Robustness-Superposition-causality](https://github.com/Brokttv/Robustness-Superposition-causality) (MIT license, commit `26fadfa8`), with the license notice kept at the top of each copied file; `src/iuha/toy/__init__.py` lists every change made to it. The [fpernice-google/superposition-adversarial-toy](https://github.com/fpernice-google/superposition-adversarial-toy) reproduction has no license, so its code is read and never copied
- `scripts/`: runnable entry points. `scripts/toy_dry_run.py` trains the toy model's two arms at S = 0.9 and S = 0 (restart 0, a dry run outside the grid) and writes `scripts/toy_dry_run_results.json`. `scripts/monosemanticity_experiment/` is Indranil's code and small result files, imported from [niluiuc/monosemanticity_experiment](https://github.com/niluiuc/monosemanticity_experiment) (branch `nil-research`, commit `ec7349b1`); arrays, archives, and files over 1 MB stay in that repository and are listed in its `IMPORT_MANIFEST.md`
- `tests/`: `uv run pytest`; `test_reference_boundaries.py` recomputes the Overleaf's two-concept and five-concept crossings
- `docs/`: `github-from-zero.md`, `lit-review-how-to.md`, `prereg.md`
- `config.toml`: the one file of values

## Verification scripts

`scripts/verify_toy_derivations.py` recomputes every number in Sections 7 to 10 of the Overleaf (the source paper's two-feature theory), and `scripts/verify_project1_numbers.py` recomputes the pair and pentagon boundaries of Sections 13 to 21. Both were run on 9 October 2026 and every number matched.
