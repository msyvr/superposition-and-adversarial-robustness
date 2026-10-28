# C4: resolution

**Decision: three runs per epsilon (five through X2).**

## Published response (Bereska et al., Figure 8b, 1x panel, layer 4)

| epsilon | clean | adversarial | average |
| --- | --- | --- | --- |
| 0.00 | 1.0000 | 1.0000 | 1.0000 |
| 0.01 | 2.1308 | 2.1431 | 2.1369 |
| 0.02 | 2.6684 | 2.6504 | 2.6594 |
| 0.03 | 2.7971 | 2.7986 | 2.7978 |

Least-squares slope of the average: 59.16 per unit epsilon (decision.py's slope_interval (origin/mahesh/week2-b5:src/iuha/decision.py); ordinary least squares gives 59.16). Threshold = slope / 4 = 14.79.

## sigma from the three epsilon = 0 models (layer4.1)

| Condition | Run 0 | Run 1 | Run 2 | sigma (n - 1 sd / mean) | Role |
| --- | --- | --- | --- | --- | --- |
| global rescale | 54.03 | 55.17 | 53.57 | 0.0152 | decides |
| raw | 54.16 | 54.86 | 53.82 | 0.0098 | recorded |

Upper 80 percent bound: 2.12 x sigma = 0.0323.

## Projected half-widths (global-rescale sigma, upper bound)

| Design | Half-width | k x sigma | Against the threshold |
| --- | --- | --- | --- |
| three runs per eps (12 models) | 1.86 | 122.0 x sigma | within |
| five runs per eps (20 models) | 1.36 | 89.1 x sigma | within |
| six-model endpoint fallback | 2.44 | 160.2 x sigma | recorded only |

Three runs suffice if sigma <= 0.1213; five runs if sigma <= 0.1660.
