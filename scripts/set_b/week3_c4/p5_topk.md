# P5, prediction 3: the normalized TopK error (k = 16) against the activations' scale, layer4.1

epsilon = 0 model run 0, clean inputs, every row; seeds [1001, 1002, 1003, 1004, 1005] (config.toml seeds.p5_autoencoder); activations multiplied by c, raw condition.

| c | mean error | sd | n | relative to c = 1 | fits |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 0.019707 | 0.000312 | 5 | +0.81% | 0.019453 / 0.019339 / 0.019834 / 0.020114 / 0.019793 |
| 1 | 0.019548 | 0.000380 | 5 | +0.00% | 0.019580 / 0.018902 / 0.019747 / 0.019884 / 0.019628 |
| 2 | 0.019205 | 0.000242 | 5 | -1.76% | 0.019207 / 0.018818 / 0.019453 / 0.019354 / 0.019190 |
| 4 | 0.019099 | 0.000209 | 5 | -2.30% | 0.019272 / 0.018799 / 0.019289 / 0.018975 / 0.019157 |

Welch t (95%), error(c = 4) - error(c = 0.5) = -0.000608, interval [-0.001005, -0.000211]: **excludes zero**.
Relative to c = 1, within 5% at every other c: **yes**.
The Welch interval is a description; the criterion is the 5 percent comparison (docs/prereg.md, November 8, 2026).

**Prediction 3 (equivalence criterion): holds.**
