# Week 5 C3, part 2: set (a)'s ResNet-50s at layer1, TopK late decline (k = 16, epochs 41 to 50, 490,000-row sample)

Relative decline of each fit's training loss from epoch 41 to 50; each ε's mean over seeds 1001 and 1002. Rule (docs/prereg.md, December 5, 2026, applied by the December 15 section): refit ε = 0 and ε = 5 for 150 epochs only if their declines differ by more than the seed spread and the direction could move the interval across zero.

| condition | ε = 0 | ε = 1 | ε = 3 | ε = 5 | seed spread, mean (max) | ε 0 − ε 5 | / seed spread | interval | longer training moves slope | could cross zero | refit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| standardize | 0.0116 | 0.0172 | 0.0185 | 0.0196 | 0.0002 (0.0005) | -0.0080 | 35.6 | r_p -0.0738 [-0.2295, +0.0819] | down | yes | yes |
| rescale | 0.0110 | 0.0165 | 0.0189 | 0.0194 | 0.0003 (0.0004) | -0.0085 | 28.5 | r_g -0.0841 [-0.2473, +0.0791] | down | yes | yes |

**Verdict:** Both conditions of the rule hold by direction: post the diagnostic before the TopK reading. Whether the shift could be large enough to reach zero is the owner's call, posted with its reason (as #78 and #82 were); if it could, refit ε = 0 and ε = 5 for 150 epochs. standardize: the declines differ by more than the seed spread and the direction could move the interval across zero; rescale: the declines differ by more than the seed spread and the direction could move the interval across zero. The direction is a diagnostic judgment from the late decline, not a bound on what longer training would give.
