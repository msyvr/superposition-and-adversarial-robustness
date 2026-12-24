# Week 5 C3, part 2: set (a)'s ResNet-50s at layer1, the 150-epoch TopK refits (k = 16)

ε = 0 and ε = 5, both conditions, seeds 1001 and 1002, on the 490,000-row sample; each fit scored on every sampled row after every epoch. The ratio is ε = 5's error over ε = 0's, the form the normalized slopes read; values are means over the two seeds. Run because the late-decline check's two conditions hold (stage_late_decline_layer1.md); Monica, December 16.

| condition | ε = 0, epoch 50 | ε = 5, epoch 50 | ratio, 50 | ε = 0, epoch 150 | ε = 5, epoch 150 | ratio, 150 | ratio moved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| standardize | 0.16110 | 0.09191 | 0.5705 | 0.15561 | 0.08619 | 0.5539 | down (-0.0166) |
| rescale | 0.15885 | 0.08214 | 0.5171 | 0.15328 | 0.07666 | 0.5002 | down (-0.0169) |

Check: each refit's error at epoch 50 beside the 50-epoch run's fit at the same model, condition and seed (relative difference).

| condition | ε 0, seed 1001 | ε 0, seed 1002 | ε 5, seed 1001 | ε 5, seed 1002 |
| --- | --- | --- | --- | --- |
| standardize | 0.16083 vs 0.16083 (+0.00%) | 0.16136 vs 0.16136 (+0.00%) | 0.09171 vs 0.09171 (+0.00%) | 0.09210 vs 0.09210 (+0.00%) |
| rescale | 0.15875 vs 0.15875 (+0.00%) | 0.15895 vs 0.15895 (+0.00%) | 0.08226 vs 0.08226 (+0.00%) | 0.08202 vs 0.08202 (+0.00%) |

Platform: NVIDIA A100-SXM4-40GB, torch 2.11.0+cu130, TF32 off; code at ac7c15c.
