# Week 5 C1: set (b) accuracy under Gaussian noise

Top-1 accuracy (%) on the 10,000 CIFAR-10 test images; noise of l2 norm sigma x the mean input norm (29.0994), one fixed draw per image (seed 0) scaled to each sigma, not clipped. PGD-20 (l-inf 0.03) is copied from week 4 C2's manipulation_check.json.

| group | epsilon | run | clean | sigma 0.05 | sigma 0.1 | sigma 0.2 | sigma 0.4 | PGD-20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t4 | 0 | 0 | 88.57 | 82.60 | 63.17 | 26.53 | 14.41 | 0.00 |
| t4 | 0 | 1 | 88.93 | 83.17 | 62.69 | 24.27 | 12.87 | 0.00 |
| t4 | 0 | 2 | 89.36 | 82.92 | 62.99 | 26.37 | 13.90 | 0.00 |
| adversarial | 0.01 | 0 | 84.36 | 84.13 | 83.69 | 77.29 | 46.95 | 25.06 |
| adversarial | 0.01 | 1 | 84.26 | 84.08 | 83.24 | 74.80 | 45.33 | 23.95 |
| adversarial | 0.01 | 2 | 84.90 | 84.64 | 83.25 | 74.20 | 41.73 | 24.70 |
| adversarial | 0.02 | 0 | 80.80 | 80.80 | 80.47 | 75.49 | 54.34 | 34.18 |
| adversarial | 0.02 | 1 | 81.22 | 81.06 | 80.08 | 73.28 | 49.27 | 34.56 |
| adversarial | 0.02 | 2 | 80.71 | 80.55 | 79.57 | 73.20 | 47.04 | 34.43 |
| adversarial | 0.03 | 0 | 77.90 | 77.85 | 77.39 | 73.66 | 55.27 | 37.45 |
| adversarial | 0.03 | 1 | 78.40 | 78.40 | 77.53 | 72.27 | 52.40 | 37.26 |
| adversarial | 0.03 | 2 | 78.16 | 78.16 | 77.07 | 71.21 | 47.52 | 37.16 |

Mean over the three runs:

| epsilon | clean | sigma 0.05 | sigma 0.1 | sigma 0.2 | sigma 0.4 | PGD-20 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 88.95 | 82.90 | 62.95 | 25.72 | 13.73 | 0.00 |
| 0.01 | 84.51 | 84.28 | 83.39 | 75.43 | 44.67 | 24.57 |
| 0.02 | 80.91 | 80.80 | 80.04 | 73.99 | 50.22 | 34.39 |
| 0.03 | 78.15 | 78.14 | 77.33 | 72.38 | 51.73 | 37.29 |

GPU: NVIDIA A100-SXM4-80GB; torch 2.11.0+cu130; TF32 off.
