# Week 7 Z3: the l-inf ResNet-18 series' TopK late decline (k = 16, epochs 41 to 50)

Relative decline of each fit's training loss from epoch 41 to 50; each ε's mean over seeds 1001 and 1002. Rule (docs/prereg.md, December 5, 2026): refit ε = 0 and ε = 8/255 for 150 epochs only if their declines differ by more than the seed spread and the direction could move the interval across zero.

| condition | ε = 0 | ε = 1/255 | ε = 4/255 | ε = 8/255 | seed spread, mean (max) | ε 0 − ε 8 | / seed spread | interval | longer training moves slope | could cross zero | refit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| standardize | 0.0087 | 0.0081 | 0.0090 | 0.0096 | 0.0002 (0.0003) | -0.0010 | 5.3 | r_p -0.0249 [-0.0302, -0.0195] | down | no | no |
| rescale | 0.0088 | 0.0084 | 0.0091 | 0.0103 | 0.0001 (0.0003) | -0.0015 | 14.1 | r_g -0.0265 [-0.0328, -0.0202] | down | no | no |

**Verdict:** No refit: the diagnostic and the reason are recorded. standardize: by the direction of the late decline, longer training would move the slope down, away from zero, since r_p's interval lies below zero; rescale: by the direction of the late decline, longer training would move the slope down, away from zero, since r_g's interval lies below zero. The direction is a diagnostic judgment from the late decline, not a bound on what longer training would give.
