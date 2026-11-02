# Week 3, task B6: the penalty arm's coefficient at every sparsity

`tune_penalty.py` tunes the penalty arm's coefficient at each of the 30 sparsities by the registered rule (`docs/prereg.md`, "The weight-penalty arm's tuning and inclusion rule"; week 2, B4): bisection on the log of the coefficient over [10⁻⁵, 10⁻¹], at most 20 steps, until the mean FPD of the penalty models at tuning seeds 101 to 103 is within 2 percent of the adversarial arm's ten-restart mean FPD at that sparsity. The targets are read from B5's 300 saved models, and each one's sha256 is recorded beside its FPD, so B7 can check it tuned against the same files.

```
uv run python scripts/toy/week3_b6/tune_penalty.py
```

Every sparsity tunes at once (`iuha.toy.penalty.tune_all`), so all 30 share the 8 processes: a sparsity's next coefficient is chosen by replaying `tune()` itself on the steps finished so far, not a copy of its loop, so the rule applied is the registered one exactly. Each tuning model's FPD is saved under `states/toy/b6_tuning/` (never committed) as it finishes, so an interrupted run resumes. FPD is the only readout taken on tuning models. `--steps`, `--restarts` and `--grid-points` are for quick checks, and need their own `--checkpoints`, `--states` and `--out`.

## The coefficients

**Every sparsity converged**, in 2 to 7 steps, 336 tuning models in all, in 2 hours 33 minutes on 8 processes. The largest gap is 1.92 percent (S = 0.1468). The coefficients run from 3.2 × 10⁻⁵ to 10⁻⁴; the first step, 10⁻³, left the mean FPD far below the target at every sparsity (0.55 at most, against targets of 0.96 and above), so each bisection moved to the lower half at once.

| Index | S | Target FPD | Steps | Coefficient | Mean FPD | Gap |
| --: | --: | --: | --: | --: | --: | --: |
| 0 | 0.0000 | 0.9589 | 2 | 1.000 × 10⁻⁴ | 0.9432 | −1.63% |
| 1 | 0.0763 | 0.9798 | 2 | 1.000 × 10⁻⁴ | 0.9614 | −1.88% |
| 2 | 0.1468 | 1.0068 | 3 | 3.162 × 10⁻⁵ | 1.0261 | +1.92% |
| 3 | 0.2120 | 1.0221 | 2 | 1.000 × 10⁻⁴ | 1.0059 | −1.59% |
| 4 | 0.2721 | 1.0412 | 2 | 1.000 × 10⁻⁴ | 1.0374 | −0.37% |
| 5 | 0.3277 | 1.0742 | 2 | 1.000 × 10⁻⁴ | 1.0872 | +1.21% |
| 6 | 0.3790 | 1.2285 | 4 | 5.623 × 10⁻⁵ | 1.2147 | −1.13% |
| 7 | 0.4264 | 1.3998 | 2 | 1.000 × 10⁻⁴ | 1.3790 | −1.48% |
| 8 | 0.4702 | 1.5833 | 2 | 1.000 × 10⁻⁴ | 1.5791 | −0.27% |
| 9 | 0.5106 | 1.7416 | 5 | 7.499 × 10⁻⁵ | 1.7478 | +0.36% |
| 10 | 0.5480 | 1.8449 | 4 | 5.623 × 10⁻⁵ | 1.8524 | +0.40% |
| 11 | 0.5825 | 1.9025 | 3 | 3.162 × 10⁻⁵ | 1.9361 | +1.76% |
| 12 | 0.6143 | 1.9358 | 3 | 3.162 × 10⁻⁵ | 1.9588 | +1.19% |
| 13 | 0.6438 | 1.9576 | 3 | 3.162 × 10⁻⁵ | 1.9729 | +0.78% |
| 14 | 0.6710 | 1.9711 | 3 | 3.162 × 10⁻⁵ | 1.9799 | +0.45% |
| 15 | 0.6961 | 1.9809 | 3 | 3.162 × 10⁻⁵ | 1.9838 | +0.15% |
| 16 | 0.7193 | 1.9888 | 3 | 3.162 × 10⁻⁵ | 1.9850 | −0.20% |
| 17 | 0.7407 | 1.9952 | 3 | 3.162 × 10⁻⁵ | 1.9843 | −0.55% |
| 18 | 0.7605 | 2.0076 | 5 | 4.217 × 10⁻⁵ | 2.0389 | +1.56% |
| 19 | 0.7788 | 2.0444 | 6 | 6.494 × 10⁻⁵ | 2.0618 | +0.85% |
| 20 | 0.7957 | 2.2183 | 4 | 5.623 × 10⁻⁵ | 2.2543 | +1.63% |
| 21 | 0.8113 | 2.3552 | 4 | 5.623 × 10⁻⁵ | 2.3782 | +0.97% |
| 22 | 0.8257 | 2.5032 | 4 | 5.623 × 10⁻⁵ | 2.4800 | −0.93% |
| 23 | 0.8390 | 2.6612 | 7 | 5.233 × 10⁻⁵ | 2.6508 | −0.39% |
| 24 | 0.8513 | 2.8180 | 6 | 4.870 × 10⁻⁵ | 2.8236 | +0.20% |
| 25 | 0.8626 | 2.9840 | 5 | 4.217 × 10⁻⁵ | 3.0166 | +1.09% |
| 26 | 0.8731 | 3.1592 | 5 | 4.217 × 10⁻⁵ | 3.1416 | −0.56% |
| 27 | 0.8828 | 3.3663 | 6 | 3.652 × 10⁻⁵ | 3.3959 | +0.88% |
| 28 | 0.8917 | 3.5729 | 6 | 3.652 × 10⁻⁵ | 3.5418 | −0.87% |
| 29 | 0.9000 | 3.7956 | 3 | 3.162 × 10⁻⁵ | 3.8185 | +0.60% |

`tuning.json` holds, per sparsity, the target with the ten adversarial restarts' FPD and weight digests, every step with each seed's FPD, and the tuned coefficient; `not_converged` is empty.

**Week 2's test, reproduced.** At S = 0.9 the bisection took the same three steps as week 2's B4 (`scripts/toy/week2_b4/tuning_s09.json`), and its nine tuning models' FPDs equal week 2's exactly, to the last digit, at another commit and in another process pool. Only the target differs (3.7956, the ten-restart mean, against week 2's restart-0 model's 3.7642), and both runs stop at 3.162 × 10⁻⁵.

**Into the config.** The 30 values are in `config.toml`'s `[toy_penalty_tuned]`, in grid order, a section apart from `[toy_penalty]`, which holds the rule. `iuha.toy.penalty.tuned_coefficients` refuses them unless they equal `tuning.json`'s exactly, and B7 reads them from there. The task asks for them to go into the config by pull request; they are committed on `toy-week3` (`57f8882`) and reach main with the week 3 pull request. B7 trained at them before that review, and each of its weight files records its coefficient, so a coefficient changed in review would have its models refused and retrained, not reused.

**Provenance.** The run used commit `31d790e` with no uncommitted changes (`tuning.json`, field `code`). The code is `src/iuha/toy/penalty.py` (tested in `tests/test_toy_penalty.py` and `tests/test_toy_penalty_grid.py`) and this folder's script (`tests/test_toy_b6_script.py`).
