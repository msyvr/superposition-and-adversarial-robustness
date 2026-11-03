# Week 3, task B7: the penalty arm on the full grid, and the inclusion check

`penalty_grid.py` trains the penalty arm at each of the 30 sparsities, restarts 1 to 10, at B6's tuned coefficients, then applies the registered inclusion check (`docs/prereg.md`, "The weight-penalty arm's tuning and inclusion rule"; week 2, B4). Each model adds its sparsity's coefficient times ‖W‖²_F to the standard loss (the bias is not penalized) and is seeded by its restart, so the three arms at one restart start from the same weights and see the same inputs.

```
uv run python scripts/toy/week3_b7/penalty_grid.py
```

The coefficients are read from `config.toml`'s `[toy_penalty_tuned]`, which must equal B6's `tuning.json` exactly, and the adversarial models the check compares against must be the files B6 tuned to, digest for digest; either mismatch stops the script. A penalty model takes about 3.2 minutes with eight running at once, as a standard model does, so the grid takes about two hours on 8 processes. Files are written whole or not at all and each records its coefficient, so an interrupted run resumes, and a file trained at another coefficient is refused. `--steps`, `--restarts` and `--grid-points` are for quick checks; they take the coefficients from `--tuning` and need their own `--checkpoints` and `--out`.

**Weights.** Each model's W and b go to `checkpoints/toy/penalty/s{sparsity index}_r{restart}.npz` (never committed), and all 300 are in the track's private Kaggle dataset, [`edaraumamaheswar/iuha-toy-checkpoints`](https://www.kaggle.com/datasets/edaraumamaheswar/iuha-toy-checkpoints), folder `penalty/`, uploaded on 2 November 2026. `inclusion.json` gives each file's sha256, and a fresh download of the dataset matched every one.

**FPD only.** FPD is the only readout computed on a penalty-arm model here. The kept and excluded sparsities are posted, and `inclusion.json` committed, before any other readout is computed on one; B8 refuses the penalty arm until the file is committed.

## The inclusion check

A sparsity is kept if the penalty arm's ten-restart mean FPD is within 5 percent of the adversarial arm's; the excluded sparsities are dropped from every arm.

**Every sparsity is kept**, 30 of 30, so the superposition range (indices 4 to 29, S = 0.2721 to 0.9; week 2, B2) is kept whole. The gaps run from −3.17 percent (S = 0.7788) to +1.76 percent; two exceed B6's 2 percent tuning tolerance (S = 0.4264, −2.21 percent; S = 0.7788, −3.17 percent), as ten other seeds can, and none comes near the 5 percent.

| Index | S | Coefficient | Penalty FPD | Adversarial FPD | Gap | Kept |
| --: | --: | --: | --: | --: | --: | :-: |
| 0 | 0.0000 | 1.000 × 10⁻⁴ | 0.9432 | 0.9589 | −1.63% | yes |
| 1 | 0.0763 | 1.000 × 10⁻⁴ | 0.9617 | 0.9798 | −1.85% | yes |
| 2 | 0.1468 | 3.162 × 10⁻⁵ | 1.0241 | 1.0068 | +1.72% | yes |
| 3 | 0.2120 | 1.000 × 10⁻⁴ | 1.0055 | 1.0221 | −1.62% | yes |
| 4 | 0.2721 | 1.000 × 10⁻⁴ | 1.0392 | 1.0412 | −0.20% | yes |
| 5 | 0.3277 | 1.000 × 10⁻⁴ | 1.0855 | 1.0742 | +1.05% | yes |
| 6 | 0.3790 | 5.623 × 10⁻⁵ | 1.2047 | 1.2285 | −1.94% | yes |
| 7 | 0.4264 | 1.000 × 10⁻⁴ | 1.3688 | 1.3998 | −2.21% | yes |
| 8 | 0.4702 | 1.000 × 10⁻⁴ | 1.5710 | 1.5833 | −0.78% | yes |
| 9 | 0.5106 | 7.499 × 10⁻⁵ | 1.7465 | 1.7416 | +0.28% | yes |
| 10 | 0.5480 | 5.623 × 10⁻⁵ | 1.8514 | 1.8449 | +0.35% | yes |
| 11 | 0.5825 | 3.162 × 10⁻⁵ | 1.9360 | 1.9025 | +1.76% | yes |
| 12 | 0.6143 | 3.162 × 10⁻⁵ | 1.9595 | 1.9358 | +1.22% | yes |
| 13 | 0.6438 | 3.162 × 10⁻⁵ | 1.9735 | 1.9576 | +0.81% | yes |
| 14 | 0.6710 | 3.162 × 10⁻⁵ | 1.9810 | 1.9711 | +0.50% | yes |
| 15 | 0.6961 | 3.162 × 10⁻⁵ | 1.9847 | 1.9809 | +0.19% | yes |
| 16 | 0.7193 | 3.162 × 10⁻⁵ | 1.9855 | 1.9888 | −0.17% | yes |
| 17 | 0.7407 | 3.162 × 10⁻⁵ | 2.0022 | 1.9952 | +0.35% | yes |
| 18 | 0.7605 | 4.217 × 10⁻⁵ | 2.0162 | 2.0076 | +0.43% | yes |
| 19 | 0.7788 | 6.494 × 10⁻⁵ | 1.9796 | 2.0444 | −3.17% | yes |
| 20 | 0.7957 | 5.623 × 10⁻⁵ | 2.2145 | 2.2183 | −0.17% | yes |
| 21 | 0.8113 | 5.623 × 10⁻⁵ | 2.3547 | 2.3552 | −0.02% | yes |
| 22 | 0.8257 | 5.623 × 10⁻⁵ | 2.4851 | 2.5032 | −0.72% | yes |
| 23 | 0.8390 | 5.233 × 10⁻⁵ | 2.6301 | 2.6612 | −1.17% | yes |
| 24 | 0.8513 | 4.870 × 10⁻⁵ | 2.8155 | 2.8180 | −0.09% | yes |
| 25 | 0.8626 | 4.217 × 10⁻⁵ | 3.0282 | 2.9840 | +1.48% | yes |
| 26 | 0.8731 | 4.217 × 10⁻⁵ | 3.1562 | 3.1592 | −0.09% | yes |
| 27 | 0.8828 | 3.652 × 10⁻⁵ | 3.4012 | 3.3663 | +1.04% | yes |
| 28 | 0.8917 | 3.652 × 10⁻⁵ | 3.5523 | 3.5729 | −0.58% | yes |
| 29 | 0.9000 | 3.162 × 10⁻⁵ | 3.8364 | 3.7956 | +1.08% | yes |

`inclusion.json` holds every penalty model's FPD and weight digest, each sparsity's two means and gap, the kept and excluded indices, and the kept ones within the superposition range.

**This run.** From commit `57f8882`, with no uncommitted changes. The 300 models trained in about two hours of compute; the laptop slept for 110 minutes partway (lid closed on battery), and the run continued on waking.

The code is `src/iuha/toy/penalty.py` (`tests/test_toy_penalty.py`, `tests/test_toy_penalty_grid.py`), `src/iuha/toy/grid.py` (`tests/test_toy_grid.py`), and this folder's script (`tests/test_toy_b7_script.py`).
