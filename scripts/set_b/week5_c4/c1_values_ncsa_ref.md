# Week 4 C1: count and comparison statistic (global rescale to the ncsa models)

## layer4.1

| group | epsilon | run | condition | count | comparison | TopK error, k = 16 |
| --- | --- | --- | --- | --- | --- | --- |
| adversarial | 0.01 | 0 | raw | 186.33 | 361.21 |  |
| adversarial | 0.01 | 0 | rescale | 172.89 | 361.21 | 0.0653 |
| adversarial | 0.01 | 0 | standardize |  |  | 0.0744 |
| adversarial | 0.01 | 1 | raw | 184.86 | 364.75 |  |
| adversarial | 0.01 | 1 | rescale | 169.56 | 364.75 | 0.0634 |
| adversarial | 0.01 | 1 | standardize |  |  | 0.0726 |
| adversarial | 0.01 | 2 | raw | 169.53 | 357.83 |  |
| adversarial | 0.01 | 2 | rescale | 156.73 | 357.83 | 0.0573 |
| adversarial | 0.01 | 2 | standardize |  |  | 0.0630 |
| adversarial | 0.02 | 0 | raw | 242.68 | 411.83 |  |
| adversarial | 0.02 | 0 | rescale | 219.68 | 411.83 | 0.0667 |
| adversarial | 0.02 | 0 | standardize |  |  | 0.0751 |
| adversarial | 0.02 | 1 | raw | 268.11 | 423.87 |  |
| adversarial | 0.02 | 1 | rescale | 245.30 | 423.87 | 0.0764 |
| adversarial | 0.02 | 1 | standardize |  |  | 0.0856 |
| adversarial | 0.02 | 2 | raw | 287.95 | 432.19 |  |
| adversarial | 0.02 | 2 | rescale | 260.83 | 432.19 | 0.0781 |
| adversarial | 0.02 | 2 | standardize |  |  | 0.0886 |
| adversarial | 0.03 | 0 | raw | 295.24 | 448.43 |  |
| adversarial | 0.03 | 0 | rescale | 268.48 | 448.43 | 0.0734 |
| adversarial | 0.03 | 0 | standardize |  |  | 0.0896 |
| adversarial | 0.03 | 1 | raw | 306.95 | 462.76 |  |
| adversarial | 0.03 | 1 | rescale | 283.96 | 462.76 | 0.0740 |
| adversarial | 0.03 | 1 | standardize |  |  | 0.0918 |
| adversarial | 0.03 | 2 | raw | 335.66 | 473.81 |  |
| adversarial | 0.03 | 2 | rescale | 309.73 | 473.81 | 0.0781 |
| adversarial | 0.03 | 2 | standardize |  |  | 0.0919 |
| ncsa | 0 | 0 | raw | 55.93 | 199.73 |  |
| ncsa | 0 | 0 | rescale | 56.52 | 199.73 | 0.0205 |
| ncsa | 0 | 0 | standardize |  |  | 0.0208 |
| ncsa | 0 | 1 | raw | 51.11 | 188.17 |  |
| ncsa | 0 | 1 | rescale | 50.08 | 188.17 | 0.0192 |
| ncsa | 0 | 1 | standardize |  |  | 0.0205 |
| ncsa | 0 | 2 | raw | 50.09 | 182.83 |  |
| ncsa | 0 | 2 | rescale | 50.26 | 182.83 | 0.0183 |
| ncsa | 0 | 2 | standardize |  |  | 0.0193 |
| ncsa | 0 | 3 | raw | 49.98 | 186.85 |  |
| ncsa | 0 | 3 | rescale | 50.43 | 186.85 | 0.0177 |
| ncsa | 0 | 3 | standardize | 183.79 | 280.89 | 0.0189 |
| ncsa | 0 | 4 | raw | 52.08 | 188.79 |  |
| ncsa | 0 | 4 | rescale | 52.43 | 188.79 | 0.0189 |
| ncsa | 0 | 4 | standardize | 186.26 | 294.11 | 0.0196 |
