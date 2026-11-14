# Week 5 B3: set (c)'s count, comparison statistic and TopK error (layer4.1)

Global rescale to the mean clean norm of all six models. Tesla T4, torch 2.11.0+cu130, TF32 off.

| group | run | condition | count | comparison | TopK error, k = 16 |
| --- | --- | --- | --- | --- | --- |
| robust | 0 | raw | 67.30 | 214.30 |  |
| robust | 0 | rescale | 70.65 | 214.30 | 0.0231 |
| robust | 0 | standardize | 239.33 | 341.95 | 0.0272 |
| robust | 1 | raw | 62.18 | 202.68 |  |
| robust | 1 | rescale | 66.23 | 202.68 | 0.0222 |
| robust | 1 | standardize | 240.73 | 335.31 | 0.0274 |
| robust | 2 | raw | 59.92 | 203.92 |  |
| robust | 2 | rescale | 62.93 | 203.92 | 0.0215 |
| robust | 2 | standardize | 200.34 | 307.89 | 0.0236 |
| non_robust | 0 | raw | 24.82 | 66.40 |  |
| non_robust | 0 | rescale | 24.11 | 66.40 | 0.0089 |
| non_robust | 0 | standardize | 66.41 | 103.96 | 0.0084 |
| non_robust | 1 | raw | 24.98 | 68.52 |  |
| non_robust | 1 | rescale | 24.30 | 68.52 | 0.0074 |
| non_robust | 1 | standardize | 67.71 | 105.60 | 0.0078 |
| non_robust | 2 | raw | 25.48 | 72.12 |  |
| non_robust | 2 | rescale | 24.69 | 72.12 | 0.0076 |
| non_robust | 2 | standardize | 69.19 | 110.79 | 0.0084 |

| group | run | clean accuracy | mean clean norm |
| --- | --- | --- | --- |
| robust | 0 | 79.21 | 4.7117 |
| robust | 1 | 79.60 | 4.7334 |
| robust | 2 | 79.69 | 4.6991 |
| non_robust | 0 | 82.70 | 5.7576 |
| non_robust | 1 | 83.19 | 5.6981 |
| non_robust | 2 | 82.74 | 5.7542 |
