# Week 5 B2: set (a)'s TopK fits' late decline by ε (epochs 41 to 50)

Relative decline of each k = 16 fit's training loss from epoch 41 to epoch 50, at layer4 of the four ResNet-50s; each ε's mean over its two seeds (1001, 1002 in brackets). Seed spread: per model, |decline at seed 1001 − decline at seed 1002|, mean (max) over the four models.

| Condition | ℓ2 ε = 0 | ℓ2 ε = 1 | ℓ2 ε = 3 | ℓ2 ε = 5 | Seed spread | ε range / seed spread | Set (b)'s, k = 16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| standardize | 0.0239 [0.0244, 0.0234] | 0.0243 [0.0245, 0.0242] | 0.0255 [0.0253, 0.0257] | 0.0253 [0.0258, 0.0249] | 0.0006 (0.0009) | 2.6 | 17.0 |
| rescale | 0.0251 [0.0255, 0.0247] | 0.0257 [0.0257, 0.0258] | 0.0259 [0.0259, 0.0259] | 0.0261 [0.0256, 0.0266] | 0.0005 (0.0010) | 2.2 | 5.9 |

Lowest minus highest ε (mean decline), and the fits whose loss falls at every epoch from 41 to 50:

| Condition | Set (a), ℓ2 ε = 0 − 5 | Set (b), ε = 0 − 0.03 | Set (a) fits falling every epoch |
| --- | --- | --- | --- |
| standardize | -0.0015 | +0.0399 | 8 of 8 |
| rescale | -0.0010 | +0.0244 | 8 of 8 |

Below set (b)'s ratio in both conditions: set (a)'s decline does not differ by ε as much as set (b)'s did, so no 150-epoch refit follows.

Every input checked out: 50 epochs run and 50 finite losses per fit, both seeds, rule epochs and epochs run as in the per-seed file, and set (b)'s result clean over the same window.

Read: `scripts/set_a/week3_c6/set_a_c6_resnet50_topk_k16_epochs.json` at `6f11488`, `scripts/set_a/week3_c6/set_a_c6_resnet50_per_seed.csv` at `6f11488`, `scripts/set_b/week4_b2/b2_topk_late_decline.json` at `6c20383`.
