# Week 4 C1: count and comparison statistic (global rescale to the t4x5 models)

## layer4.1

| group | epsilon | run | condition | count | comparison | TopK error, k = 16 |
| --- | --- | --- | --- | --- | --- | --- |
| t4 | 0 | 0 | rescale | 54.40 | 194.86 | 0.0194 |
| t4 | 0 | 1 | rescale | 54.64 | 195.69 | 0.0198 |
| t4 | 0 | 2 | rescale | 53.25 | 195.63 | 0.0192 |
| t4 | 0 | 3 | rescale | 51.37 | 186.60 | 0.0182 |
| t4 | 0 | 4 | rescale | 51.27 | 188.79 | 0.0185 |
| adversarial | 0.01 | 0 | rescale | 173.01 | 361.21 | 0.0653 |
| adversarial | 0.01 | 1 | rescale | 169.44 | 364.75 | 0.0634 |
| adversarial | 0.01 | 2 | rescale | 157.72 | 357.83 | 0.0578 |
| adversarial | 0.01 | 3 | rescale | 184.34 | 371.58 | 0.0678 |
| adversarial | 0.01 | 4 | rescale | 157.83 | 357.24 | 0.0594 |
| adversarial | 0.02 | 0 | rescale | 218.52 | 411.83 | 0.0669 |
| adversarial | 0.02 | 1 | rescale | 244.33 | 423.87 | 0.0763 |
| adversarial | 0.02 | 2 | rescale | 261.62 | 432.19 | 0.0780 |
| adversarial | 0.02 | 3 | rescale | 216.29 | 416.10 | 0.0645 |
| adversarial | 0.02 | 4 | rescale | 217.10 | 411.12 | 0.0688 |
| adversarial | 0.03 | 0 | rescale | 268.46 | 448.43 | 0.0732 |
| adversarial | 0.03 | 1 | rescale | 283.04 | 462.76 | 0.0739 |
| adversarial | 0.03 | 2 | rescale | 310.76 | 473.81 | 0.0783 |
| adversarial | 0.03 | 3 | rescale | 323.52 | 476.72 | 0.0865 |
| adversarial | 0.03 | 4 | rescale | 279.50 | 455.58 | 0.0772 |
