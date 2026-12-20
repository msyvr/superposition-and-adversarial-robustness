# Week 5 C3, part 2: set (a)'s ResNet-50s at layer2, TopK late decline (k = 16, epochs 41 to 50, 490,000-row sample)

Relative decline of each fit's training loss from epoch 41 to 50; each ε's mean over seeds 1001 and 1002. Rule (docs/prereg.md, December 5, 2026, applied by the December 15 section): refit ε = 0 and ε = 5 for 150 epochs only if their declines differ by more than the seed spread and the direction could move the interval across zero.

| condition | ε = 0 | ε = 1 | ε = 3 | ε = 5 | seed spread, mean (max) | ε 0 − ε 5 | / seed spread | interval | longer training moves slope | could cross zero | refit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| standardize | 0.0086 | 0.0123 | 0.0140 | 0.0144 | 0.0002 (0.0004) | -0.0058 | 25.6 | r_p -0.0725 [-0.2290, +0.0840] | down | yes | yes |
| rescale | 0.0083 | 0.0120 | 0.0139 | 0.0147 | 0.0002 (0.0004) | -0.0064 | 34.6 | r_g -0.0757 [-0.2369, +0.0856] | down | yes | yes |

**Verdict:** Both conditions of the rule hold by direction: post the diagnostic before the TopK reading. Whether the shift could be large enough to reach zero is the owner's call, posted with its reason (as #78 and #82 were); if it could, refit ε = 0 and ε = 5 for 150 epochs. standardize: the declines differ by more than the seed spread and the direction could move the interval across zero; rescale: the declines differ by more than the seed spread and the direction could move the interval across zero. The direction is a diagnostic judgment from the late decline, not a bound on what longer training would give.
