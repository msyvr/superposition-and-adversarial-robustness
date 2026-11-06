# Week 2, task B2: P4 and the superposition range

`p4.py` compares the standard arm's mean FPD over its ten restarts (week 2, B1: `scripts/toy/week2_b1/standard_grid.json`) with the fpernice reproduction's saved values, and then records the superposition range. It writes `p4.json` beside itself.

```
uv run python scripts/toy/week2_b2/p4.py
```

**The reference.** `data/metrics.npz` of [fpernice-google/superposition-adversarial-toy](https://github.com/fpernice-google/superposition-adversarial-toy) at commit `89d6c1d`. The script downloads it once to `states/reference/` (never committed) and checks it against the sha256 in `config.toml`'s `[toy_checks]`. That repository has no license, so only this data file is read, never its code. Only three of its arrays are read: `sparsity`, `density` (checked to be 1 − sparsity) and `fpd_std`. Its README defines FPD as ‖W‖²_F / m with m = 20, as this project does. Its values come from one seed at 10,000 steps with batch 4,096, so gaps of a few percent are expected.

**The comparison.** At each of fpernice's sparsities, the team's mean FPD is interpolated linearly in log(1 − S), the coordinate in which both grids are evenly spaced. The gap is team / fpernice − 1. The thresholds in `[toy_checks]` are the research doc's conventions.

## Result

**P4: pass.** All ten compared sparsities are within 10 percent, with gaps of both signs.

| S | fpernice | team | gap |
| --: | --: | --: | --: |
| 0.0000 | 1.004 | 1.011 | +0.7% |
| 0.2216 | 1.080 | 1.088 | +0.7% |
| 0.3940 | 1.367 | 1.397 | +2.2% |
| 0.5283 | 1.882 | 1.924 | +2.2% |
| 0.6328 | 1.972 | 2.023 | +2.6% |
| 0.7142 | 2.160 | 2.050 | −5.1% |
| 0.7775 | 2.597 | 2.621 | +0.9% |
| 0.8268 | 3.244 | 3.180 | −2.0% |
| 0.8652 | 3.906 | 3.913 | +0.2% |
| 0.8950 | 4.727 | 4.719 | −0.2% |

**Not compared.** Five of fpernice's 15 sparsities, from 0.9183 to 0.9700, lie above S = 0.9, where the team's grid (Gorton and Lewis's) ends. The team has no models there, and extrapolating would invent values, so they are listed in `p4.json` and not compared.

**The superposition range** is the set of sparsities where the standard arm's mean FPD exceeds 1.1. It is 26 of the 30 sparsities, grid indices 4 to 29 (S = 0.2721 to 0.9000), with no gaps. The mean FPD at the two sparsities around 1.1, 1.081 at S = 0.2120 and 1.126 at S = 0.2721, are each more than six restart standard deviations from it. The range is neither empty nor every sparsity, so it needs no decision from the mentor. The script computes it only when P4 passes or passes with gaps recorded; on any other outcome it records the outcome, prints what to do, and exits with status 1. Nothing was tuned toward fpernice's values.

**One case the rule leaves out.** Gaps all of one sign, some above 10 percent but not all, and none above 20 percent are not a pass, a pass with gaps (which needs both signs), or a difference. `src/iuha/toy/p4.py` reports that case as "not covered by the rule", for the mentor to decide. It did not arise here.

**A reading of the rule to confirm.** "Gaps of both signs" is read literally: one gap of each sign, of any size, is enough. So gaps of −18, −15, −12, and +0.1 percent would pass with gaps recorded. If the rule meant both signs among the larger gaps, it should say so before the preregistration. It does not affect this result, which is a pass.

The code is `src/iuha/toy/p4.py` (tested in `tests/test_toy_p4.py`) and this folder's script (`tests/test_toy_p4_script.py`).
