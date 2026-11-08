# Week 3, task B5: the adversarial arm on the full grid

`adversarial_grid.py` trains the adversarial arm at each of the 30 sparsities of the grid, restarts 1 to 10, with every value from `config.toml`'s `[toy]` section. The attack and the mixture are Section 3.1.4's: a one-step L2 attack at 0.1 of each input's own norm (after noise of 1e-4, Section 3.1.3), and the loss half clean and half attacked (`adversarial_mix = 0.5`). Each model is seeded by its restart, as the standard arm's were (week 2, B1), so both arms at one restart start from the same weights and see the same inputs. Its measuring inputs come from seed 1,000,000 + restart.

```
uv run python scripts/toy/week3_b5/adversarial_grid.py
```

It trains on 8 CPU processes by default (the machine's cores minus two; `--workers` changes it). An adversarial model takes about 9 minutes with eight running at once, three times a standard model, since the attack adds a gradient pass at every step; the grid takes about 6 hours. A model's file is written under a temporary name and renamed when complete, so a file that exists is whole, and a model whose file exists is not retrained: an interrupted run resumes. Every saved file is checked before any training starts, and one trained with other settings or for another job is refused. `--steps` and `--restarts` are for quick checks, and need their own `--checkpoints` and `--out`.

**This run.** From commit `0d6532f`, with no uncommitted changes, in two sittings: 112 models on 1 and 2 November, then a pause, then the other 188 on 2 November. The resumed run read and checked the 112 saved files and trained only the missing ones.

**Weights.** Each model's W and b go to `checkpoints/toy/adversarial/s{sparsity index}_r{restart}.npz` (never committed). The folder also holds `s29_r00.npz`, week 1's dry run (restart 0), which is not part of the grid and is never read by it. All 301 files are in the track's private Kaggle dataset, [`edaraumamaheswar/iuha-toy-checkpoints`](https://www.kaggle.com/datasets/edaraumamaheswar/iuha-toy-checkpoints), folder `adversarial/`, uploaded on 2 November 2026 (the standard arm's files are at the dataset's top level, as uploaded in week 2). Each row of `adversarial_grid.json` gives its file's sha256, and a fresh download of the dataset matched every one.

**Readouts**, per model: week 2's (B1's `standard_grid.json` lists them): the stored count, FPD, squared-dot and fixed-energy interference, the worst-case cosine as its mean over stored features, and the hidden code's mean norm and per-unit standard deviations. Vulnerability and the count are read on every arm together, in B8.

The code is `src/iuha/toy/grid.py` (tested in `tests/test_toy_grid.py`), `src/iuha/toy/sweep.py` and `src/iuha/toy/readouts.py` (`tests/test_toy_sweep.py`, `tests/test_toy_readouts.py`), and this folder's script.

**Results.** `adversarial_grid.json` holds every model's readouts and its weight file's sha256, the settings, the commit, and each readout's mean and standard deviation over restarts at each sparsity. Its ten-restart mean FPD at each sparsity is the penalty arm's tuning target (B6).

Described, not tested here: the adversarial arm's mean FPD is below the standard arm's at every sparsity, by 0.04 to 0.21 up to S = 0.72 and by 0.16 to 1.06 above it (S = 0.9: 3.80 against 4.85). Whether that difference reproduces, on the restart values averaged over the kept sparsities, is B9's test.
