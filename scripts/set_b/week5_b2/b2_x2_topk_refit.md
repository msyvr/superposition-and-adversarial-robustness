# Week 5 B2: run 3's ε = 0 and ε = 0.03 TopK fits at 150 epochs (k = 16)

The ε = 0.03 model's error over the ε = 0 model's (each the mean of seeds 1001 and 1002), at epoch 50 and at epoch 150, beside week 4's refit of run 0.

| Condition | ε = 0, epoch 50 | ε = 0.03, epoch 50 | Ratio at 50 | ε = 0, epoch 150 | ε = 0.03, epoch 150 | Ratio at 150 | Run 0 (week 4): ratio at 50 → 150 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| standardize | 0.0193 | 0.1018 | 5.27 | 0.0137 | 0.0883 | 6.43 | 4.31 → 5.14 |
| rescale | 0.0184 | 0.0865 | 4.71 | 0.0126 | 0.0752 | 5.98 | 3.84 → 4.47 |

The ratio at other epochs (an asterisk marks an epoch at which one of the condition's fits is inside a dead-latent spike):

| Condition | 50 | 75 | 100 | 140 | 150 |
| --- | --- | --- | --- | --- | --- |
| standardize | 5.27 | 5.74 | 6.09 | 6.14* | 6.43 |
| rescale | 4.71 | 5.11 | 5.50 | 5.40 | 5.98 |

**Spikes** (an epoch's error more than 20% above the previous epoch's; over when within 5% of the lowest error of the five epochs before it). `t4/eps_0.0/run_3/standardize/seed_1001`: from epoch 136, peak 0.0314 at epoch 137 (from 0.0140), dead latents 56 → 1844, recovered by epoch 141; `t4/eps_0.0/run_3/standardize/seed_1002`: from epoch 144, peak 0.0321 at epoch 145 (from 0.0137), dead latents 79 → 1758, recovered by epoch 149; `t4/eps_0.0/run_3/rescale/seed_1002`: from epoch 135, peak 0.0198 at epoch 136 (from 0.0130), dead latents 134 → 1980, recovered by epoch 139. No spike: `t4/eps_0.0/run_3/rescale/seed_1001`, `adversarial/eps_0.03/run_3/standardize/seed_1001`, `adversarial/eps_0.03/run_3/standardize/seed_1002`, `adversarial/eps_0.03/run_3/rescale/seed_1001`, `adversarial/eps_0.03/run_3/rescale/seed_1002`.

Platform check, each fit's epoch-50 error here against C4's (A100):

| Fit | Here | C4 | Relative difference |
| --- | --- | --- | --- |
| `t4/eps_0.0/standardize/seed_1001` | 0.01941 | 0.01937 | +0.22% |
| `t4/eps_0.0/standardize/seed_1002` | 0.01922 | 0.01964 | -2.13% |
| `t4/eps_0.0/rescale/seed_1001` | 0.01822 | 0.01826 | -0.20% |
| `t4/eps_0.0/rescale/seed_1002` | 0.01849 | 0.01807 | +2.34% |
| `adversarial/eps_0.03/standardize/seed_1001` | 0.10171 | 0.10179 | -0.08% |
| `adversarial/eps_0.03/standardize/seed_1002` | 0.10184 | 0.10192 | -0.08% |
| `adversarial/eps_0.03/rescale/seed_1001` | 0.08633 | 0.08624 | +0.11% |
| `adversarial/eps_0.03/rescale/seed_1002` | 0.08672 | 0.08668 | +0.04% |
