# Week 5 C3, part 2: set (a)'s ResNet-50s at layer2, the 150-epoch TopK refits (k = 16)

ε = 0 and ε = 5, both conditions, seeds 1001 and 1002, on the 490,000-row sample; each fit scored on every sampled row after every epoch. The ratio is ε = 5's error over ε = 0's, the form the normalized slopes read; values are means over the two seeds. Run because the late-decline check's two conditions hold (stage_late_decline_layer2.md); Monica, December 16.

| condition | ε = 0, epoch 50 | ε = 5, epoch 50 | ratio, 50 | ε = 0, epoch 150 | ε = 5, epoch 150 | ratio, 150 | ratio moved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| standardize | 0.30452 | 0.17329 | 0.5691 | 0.29595 | 0.16506 | 0.5577 | down (-0.0113) |
| rescale | 0.30013 | 0.16575 | 0.5522 | 0.29135 | 0.15735 | 0.5400 | down (-0.0122) |

Check: each refit's error at epoch 50 beside the 50-epoch run's fit at the same model, condition and seed (relative difference).

| condition | ε 0, seed 1001 | ε 0, seed 1002 | ε 5, seed 1001 | ε 5, seed 1002 |
| --- | --- | --- | --- | --- |
| standardize | 0.30458 vs 0.30458 (+0.00%) | 0.30446 vs 0.30446 (+0.00%) | 0.17327 vs 0.17327 (+0.00%) | 0.17330 vs 0.17330 (+0.00%) |
| rescale | 0.29969 vs 0.29969 (+0.00%) | 0.30057 vs 0.30057 (+0.00%) | 0.16573 vs 0.16573 (+0.00%) | 0.16576 vs 0.16576 (+0.00%) |

Platform: NVIDIA A100-SXM4-40GB, torch 2.11.0+cu130, TF32 off; code at ac7c15c.
