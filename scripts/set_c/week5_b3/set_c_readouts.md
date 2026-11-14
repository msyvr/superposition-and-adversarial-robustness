# Week 5 B4: set (c)'s robustness readouts

Top-1 accuracy (%). PGD-20 at l-inf 0.03 (step 2/255, random start, seed 0) on the CIFAR-10 test set; Gaussian noise of l2 norm sigma x the mean input norm (29.0994), one draw per image (seed 0), not clipped. Tesla T4, torch 2.11.0+cu130, TF32 off.

| group | run | clean | PGD-20 | sigma 0.05 | sigma 0.1 | sigma 0.2 | sigma 0.4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| robust | 0 | 79.21 | 0.15 | 77.99 | 73.41 | 54.44 | 26.41 |
| robust | 1 | 79.60 | 0.17 | 78.60 | 73.36 | 51.24 | 23.98 |
| robust | 2 | 79.69 | 0.14 | 78.94 | 74.92 | 55.86 | 27.22 |
| non_robust | 0 | 82.70 | 0.00 | 75.15 | 43.30 | 17.08 | 12.55 |
| non_robust | 1 | 83.19 | 0.00 | 74.79 | 39.94 | 16.18 | 12.52 |
| non_robust | 2 | 82.74 | 0.00 | 75.85 | 41.65 | 18.00 | 12.26 |

Mean across the three seeds (standard deviation in brackets):

| group | clean | PGD-20 | sigma 0.05 | sigma 0.1 | sigma 0.2 | sigma 0.4 |
| --- | --- | --- | --- | --- | --- | --- |
| robust | 79.50 (0.26) | 0.15 (0.02) | 78.51 (0.48) | 73.90 (0.89) | 53.85 (2.37) | 25.87 (1.69) |
| non_robust | 82.88 (0.27) | 0.00 (0.00) | 75.26 (0.54) | 41.63 (1.68) | 17.09 (0.91) | 12.44 (0.16) |
