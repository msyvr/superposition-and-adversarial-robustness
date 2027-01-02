# Week 5 C3, part 2: set (a)'s ResNet-50s at layer3, the 150-epoch TopK refits (k = 16)

ε = 0 and ε = 5, both conditions, seeds 1001 and 1002, on the 490,000-row sample; each fit scored on every sampled row after every epoch. The ratio is ε = 5's error over ε = 0's, the form the normalized slopes read; values are means over the two seeds. Run because the late-decline check's two conditions hold (stage_late_decline_layer3.md); Monica, December 16.

| condition | ε = 0, epoch 50 | ε = 5, epoch 50 | ratio, 50 | ε = 0, epoch 150 | ε = 5, epoch 150 | ratio, 150 | ratio moved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| standardize | 0.37666 | 0.31207 | 0.8285 | 0.36629 | 0.30185 | 0.8241 | down (-0.0045) |
| rescale | 0.38093 | 0.30939 | 0.8122 | 0.36876 | 0.29901 | 0.8108 | down (-0.0014) |

Check: each refit's error at epoch 50 beside the 50-epoch run's fit at the same model, condition and seed (relative difference).

| condition | ε 0, seed 1001 | ε 0, seed 1002 | ε 5, seed 1001 | ε 5, seed 1002 |
| --- | --- | --- | --- | --- |
| standardize | 0.37668 vs 0.37668 (+0.00%) | 0.37663 vs 0.37663 (+0.00%) | 0.31202 vs 0.31202 (+0.00%) | 0.31212 vs 0.31212 (+0.00%) |
| rescale | 0.38095 vs 0.38095 (+0.00%) | 0.38091 vs 0.38091 (+0.00%) | 0.30929 vs 0.30929 (+0.00%) | 0.30949 vs 0.30949 (+0.00%) |

Platform: NVIDIA A100-SXM4-40GB, torch 2.11.0+cu130, TF32 off; code at ac7c15c.
