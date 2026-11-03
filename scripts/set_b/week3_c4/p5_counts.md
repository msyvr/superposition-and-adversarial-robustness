# P5: the count against the activations' scale, layer4.1, epsilon = 0 model run 0

Clean inputs, 10,000 test images (seed 42); autoencoder seeds [1001, 1002, 1003, 1004, 1005] (config.toml seeds.p5_autoencoder).

## Count against c (lambda = 0.1)

| c | mean | sd | n | fits |
| --- | --- | --- | --- | --- |
| 0.5 | 35.39 | 0.58 | 5 | 35.02 / 36.12 / 35.71 / 35.46 / 34.64 |
| 1 | 54.59 | 1.39 | 5 | 52.37 / 55.07 / 56.10 / 54.40 / 55.03 |
| 2 | 74.80 | 1.17 | 5 | 74.21 / 73.26 / 75.59 / 76.26 / 74.68 |
| 4 | 103.98 | 3.89 | 5 | 104.31 / 104.18 / 99.49 / 109.98 / 101.96 |

Prediction 1, the count rises with c: **yes**.

## Count at c against the count at lambda / c (unscaled)

| c | count at c (lambda 0.1) | lambda / c | count at lambda / c (c = 1) | difference | within 5% |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 35.39 | 0.2 | 35.17 | +0.6% | yes |
| 1 | 54.59 | 0.1 | 54.59 | +0.0% | yes |
| 2 | 74.80 | 0.05 | 76.09 | -1.7% | yes |
| 4 | 103.98 | 0.025 | 106.28 | -2.2% | yes |

Prediction 2, within 5 percent at every c: **yes** (at c = 1 both sides are the same fits).

## P5's test: change from c = 0.5 to c = 4 (Welch t, 95%)

count(c = 4) - count(c = 0.5) = 68.59, interval [63.80, 73.39] (df 4.2): **excludes zero**, upward.

**Decision rule 1 (excludes zero, upward): the scale explanation for the count stands; proceed.**

## Prediction 4: the count against X5's curve (commit 6f949c531856f7b9567d7e7ae48bfa401b40af6b)

Prediction 4 is unchanged from the preregistration: the count at each scale matches X5's predicted curve. X5's dated section (#28) records that its c = 1 approximation failed its own applicability gate, that the curve is not claimed as an applicable quantitative forecast, and gives no tolerance. The numbers are shown side by side; no match or mismatch verdict is drawn.

| c | measured | X5's number | difference |
| --- | --- | --- | --- |
| 0.5 | 35.39 | 42.87 | -7.48 |
| 1 | 54.59 | 51.47 | +3.13 |
| 2 | 74.80 | 57.08 | +17.72 |
| 4 | 103.98 | 60.31 | +43.67 |

Prediction 3, the normalized TopK error at k = 16 does not change with c: pending topk.py.
