# Week 4 C3: the calibration

How much of set (b)'s rise in the count could a change in activation scale alone produce? From `docs/prereg.md`
("Calibration, week 4"):

- **Ratio.** The ratio of mean activation norms, ε = 0.03 models over ε = 0 models, at layer4.1, clean inputs.
- **Prediction.** That ratio read on P5's curve (count against scale c, interpolated in log c) gives the change in the
  clean-input count that scale alone produces. If the ratio lies outside P5's grid, P5 is rerun at it.
- **Rule.** If the predicted change is less than half the observed change (a convention), scale accounts at most for
  the sign of the published result.

## Result

| | Run 0 | Run 1 | Run 2 | Mean |
| --- | --- | --- | --- | --- |
| Mean norm, ε = 0 | 5.0117 | 5.0010 | 5.0069 | 5.0065 |
| Mean norm, ε = 0.03 | 6.3328 | 6.1560 | 6.2972 | 6.2620 |
| Clean count (raw), ε = 0 | 53.6260 | 55.1127 | 53.2775 | 54.0054 |
| Clean count (raw), ε = 0.03 | 296.2132 | 306.4606 | 335.8059 | 312.8265 |

- Norm ratio, ε = 0.03 over ε = 0: **1.2508**, inside P5's grid (0.5, 1, 2, 4), so P5 is not rerun.
- P5's curve at the ratio: 61.1156; at c = 1: 54.5928.
- Predicted change from scale alone: **+6.5228** (+11.9%).
- Observed change in the clean count: **+258.8211** (+479%).
- Predicted over observed: **0.0252**, below the threshold of 0.5.

**Rule: scale accounts at most for the sign of the published result.** Taken as relative changes instead of count
units, the fraction is 0.119 / 4.79 = 0.025, practically the same, so the conclusion does not depend on that choice.

## Inputs

| Input | Source |
| --- | --- |
| Mean norms | C1's `stats_all.json` (`clean` → `mean_norm`): the mean row norm over image × position rows at layer4.1, on the 10,000 CIFAR-10 test images, for each model |
| Clean counts | C1's `count_raw.json` (`clean_mean`): the mean of the two clean-input fits (seeds 1001, 1002), raw condition |
| P5's curve | `scripts/set_b/week3_c4/p5_counts.csv`: P5's mean count at each scale c, λ = 0.1 |

C1's results are on Hugging Face (`algoverse-iua/week2-c1-checkpoints`) under
`week4_c1/t4_ref/<group>/eps_<ε>/run_<r>/layer4.1/`. They were written by `scripts/set_b/week4_c1/c1_measure.py` on a
Colab A100 (NVIDIA A100-SXM4-80GB), with TF32 off:

| Training ε | Group | Runs (training seeds 42, 43, 44) |
| --- | --- | --- |
| 0 | `t4` (the registered ε = 0 models, week 2 C1) | 0, 1, 2 |
| 0.03 | `adversarial` (week 3 C2) | 0, 1, 2 |

## Method

`src/iuha/calibration.py` (tests in `tests/test_calibration.py`):

- `norm_ratio`: the mean of the ε = 0.03 models' norms over the mean of the ε = 0 models'.
- `curve_at`: P5's curve at c, linear in log c between grid points; raises outside the grid.
- `predicted_change`: the curve at the ratio minus the curve at c = 1, with the relative change beside it.
- `apply_rule`: predicted over observed, compared with ½. A predicted change of the opposite sign counts as below ½.
- `calibrate`: all of the above from P5's curve and the six models' norms and counts.

The observed change is the ε = 0.03 models' mean clean count minus the ε = 0 models'.

## Files

| File | What it is |
| --- | --- |
| `c3_calibration.py` | reads C1's results and P5's curve, applies `calibration.py`, writes the two files below |
| `c3_calibration.json` | every model's norm and count, P5's curve, the ratio, the prediction, the rule, the GPU and the module version |
| `c3_calibration.md` | the table and the verdict |

## Running it

No GPU needed: the script only reads finished results. From the repository root, with `HF_TOKEN` set:

```bash
uv run --with huggingface_hub python scripts/set_b/week4_c3/c3_calibration.py
```

It stops if any of C1's six `stats_all.json` or `count_raw.json` files is missing. Options: `--p5` (another
`p5_counts.csv`) and `--out`.
