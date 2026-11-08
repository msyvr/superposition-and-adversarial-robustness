# Week 4 B2: run 0's ε = 0 and ε = 0.03 models refit for 150 epochs (k = 16)

Each model's TopK error, the mean of seeds 1001 and 1002, after epoch 50 and epoch 150 of the same fits. Ratio: the ε = 0.03 error over the ε = 0 error, the form the primary's normalized slopes read.

| Condition | Epoch | ε = 0 | ε = 0.03 | Ratio | Difference | Seed spread (ε = 0, ε = 0.03) |
| --- | --- | --- | --- | --- | --- | --- |
| standardize | 50 | 0.02082 | 0.08964 | 4.306 | +0.06883 | 0.00003, 0.00055 |
| standardize | 150 | 0.01508 | 0.07749 | 5.138 | +0.06241 | 0.00025, 0.00033 |
| rescale | 50 | 0.01912 | 0.07345 | 3.842 | +0.05433 | 0.00044, 0.00023 |
| rescale | 150 | 0.01411 | 0.06312 | 4.474 | +0.04901 | 0.00059, 0.00001 |

From epoch 50 to 150:

- **standardize:** the ε = 0 error changes -27.6%, the ε = 0.03 error -13.6%; the ratio +19.3%, the difference -9.3%.
- **rescale:** the ε = 0 error changes -26.2%, the ε = 0.03 error -14.1%; the ratio +16.5%, the difference -9.8%.

The ratio at other epochs (* where a fit of that condition is inside a spike):

| Condition | 50 | 75 | 100 | 140 | 150 |
| --- | --- | --- | --- | --- | --- |
| standardize | 4.306 | 4.668 | 4.874 | 5.069 | 5.138 |
| rescale | 3.842 | 4.101 | 4.311 | 4.623 | 4.474 |

**Spikes** (an epoch's error more than 20% above the previous epoch's; over when within 5% of the lowest error of the five epochs before it). `t4/eps_0.0/run_0/standardize/seed_1001`: from epoch 124, peak 0.0315 at epoch 126 (from 0.0159), dead latents 62 → 1726, recovered by epoch 130; `t4/eps_0.0/run_0/standardize/seed_1002`: from epoch 119, peak 0.0315 at epoch 120 (from 0.0162), dead latents 66 → 1656, recovered by epoch 125; `t4/eps_0.0/run_0/rescale/seed_1001`: from epoch 147, peak 0.0200 at epoch 147 (from 0.0139), dead latents 192 → 1850, recovered by epoch 150; `t4/eps_0.0/run_0/rescale/seed_1002`: from epoch 146, peak 0.0196 at epoch 147 (from 0.0137), dead latents 179 → 1824, recovered by epoch 150. No spike: `adversarial/eps_0.03/run_0/standardize/seed_1001`, `adversarial/eps_0.03/run_0/standardize/seed_1002`, `adversarial/eps_0.03/run_0/rescale/seed_1001`, `adversarial/eps_0.03/run_0/rescale/seed_1002`.

**Platform check.** Each fit's epoch-50 error here (mps, torch 2.14.1) against C1's 50-epoch fit (A100, TF32 off): largest relative difference 2.63%.
