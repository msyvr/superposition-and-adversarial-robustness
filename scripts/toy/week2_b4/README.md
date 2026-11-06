# Week 2, task B4: the weight-penalty arm and its tuning rule

The penalty arm is the control for the toy's weight measures (FPD and squared-dot interference), which cannot be rescaled as activations are. It is the standard arm with a plain penalty, a coefficient times ‖W‖²_F, added to its loss; the bias is not penalized. It is seeded as the other arms are, so all three start from the same weights and see the same inputs at one seed. A coefficient of zero gives the standard arm's model exactly (`tests/test_toy_penalty.py`).

`tune_s09.py` tests the tuning rule at S = 0.9 and writes `tuning_s09.json` beside itself.

```
uv run python scripts/toy/week2_b4/tune_s09.py
```

## The rules, registered before the arms' grids run

Both rules are in `config.toml`, section `[toy_penalty]`, and every value is a convention (task B4).

- **Tuning** (`iuha.toy.penalty.tune`). At each sparsity, bisection on the log of the coefficient over [10⁻⁵, 10⁻¹], at most 20 steps, until the mean FPD over tuning seeds 101 to 103 is within 2 percent of the adversarial arm's ten-restart mean FPD. A larger penalty gives a smaller norm, so a mean FPD above the target raises the coefficient. If no step is within 2 percent, the closest step is reported, marked not converged, and posted.
- **Inclusion** (`iuha.toy.penalty.inclusion`). A sparsity is kept if the penalty arm's ten-restart mean FPD is within 5 percent of the adversarial arm's. The 5 percent is wider than the tuning target because ten other seeds spread. The rule is checked and posted before any other readout is computed on a penalty-arm grid model. Excluded sparsities are listed with their gaps, and the same set is dropped from every arm.

## This week's test, at S = 0.9

**The target** is week 1's restart-0 adversarial model at S = 0.9, retrained on the corrected code. Its FPD, 3.764247, is identical to the committed dry run's (`scripts/toy/week1_b3/toy_dry_run_results.json`). Its weights are `checkpoints/toy/adversarial/s29_r00.npz`, sha256 `cb1a062b…f5ea` in `tuning_s09.json`.

| Step | Coefficient | FPD, seeds 101 / 102 / 103 | Mean FPD | Gap |
| --: | --: | :-- | --: | --: |
| 1 | 1.000 × 10⁻³ | 0.0000 / 0.0000 / 0.0000 | 0.0000 | −100.00% |
| 2 | 1.000 × 10⁻⁴ | 2.4222 / 2.3635 / 2.4024 | 2.3960 | −36.35% |
| 3 | 3.162 × 10⁻⁵ | 3.8164 / 3.8080 / 3.8312 | 3.8185 | +1.44% |

**The tuning converged in three steps**, at a coefficient of 3.162 × 10⁻⁵: mean FPD 3.8185 against the target's 3.7642, a gap of +1.44 percent, within the 2 percent. At 10⁻³ the penalty removes every feature, so FPD is 0. The upper half of the bracket is past where any feature survives at this sparsity, and the bisection moves out of it on the first step.

**Only FPD is recorded on tuning models.** Their vulnerability, beside the adversarial model's, would be the comparison the preregistration precedes.

**Not applied this week.** The inclusion rule needs the penalty and adversarial arms' ten-restart means, which exist only in week 3. It is tested on constructed values in `tests/test_toy_penalty.py`. This week's coefficient is not reused: week 3 tunes against the adversarial arm's ten-restart means.

**Provenance.**

- The run used commit `f02a682` with no uncommitted changes (`tuning_s09.json`, field `code`).
- Each tuning model's FPD was cached under `states/toy/b4_tuning/` (not kept); every value is in `tuning_s09.json`.
- Restart 0 and seeds 101 to 103 are outside the grid's restarts, 1 to 10, so nothing here trains the adversarial or penalty arm on the grid before the preregistration.

The code is `src/iuha/toy/penalty.py` (tested in `tests/test_toy_penalty.py`) and this folder's script (`tests/test_toy_penalty_script.py`).
