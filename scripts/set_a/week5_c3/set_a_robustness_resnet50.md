# Week 5 C3: set (a) robustness, resnet50

Top-1 accuracy (%) on the 10,000-image ImageNet validation subset. Noise: l2 norm sigma x the mean input norm (195.82 in [0, 1] pixel space), one fixed draw per image (seed 0) scaled to each sigma, not clipped. PGD-20: l2 epsilon 5, step 0.625, random start (seed 0), final iterate.

| training l2 ε | clean | sigma 0.05 | sigma 0.1 | sigma 0.2 | sigma 0.4 | PGD-20 (ε 5) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 76.22 | 73.76 | 68.96 | 57.48 | 30.51 | 0.03 |
| 1 | 70.75 | 70.37 | 66.82 | 51.23 | 21.21 | 9.36 |
| 3 | 62.95 | 62.71 | 60.65 | 49.52 | 19.24 | 24.52 |
| 5 | 56.67 | 56.49 | 55.14 | 46.27 | 19.46 | 29.36 |

GPU: NVIDIA A100-SXM4-80GB; torch 2.11.0+cu130; TF32 off.
