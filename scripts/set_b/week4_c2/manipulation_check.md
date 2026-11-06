# Week 4 C2: manipulation check

PGD-20 at l-inf epsilon = 0.03 (step 2/255, random start, seed 0), 10,000 CIFAR-10 test images, Bereska et al.'s code at `acd8e77`.

| training epsilon | run 0 | run 1 | run 2 | mean PGD-20 | mean clean |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.00 | 0.00 | 0.00 | 0.00 | 88.95 |
| 0.01 | 25.06 | 23.95 | 24.70 | 24.57 | 84.51 |
| 0.02 | 34.18 | 34.56 | 34.43 | 34.39 | 80.91 |
| 0.03 | 37.45 | 37.26 | 37.16 | 37.29 | 78.15 |

Difference, epsilon = 0.03 over epsilon = 0: **+37.29 points** (needs at least 20): **PASSED**.

