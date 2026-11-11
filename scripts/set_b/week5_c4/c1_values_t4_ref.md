# Week 4 C1: count and comparison statistic (global rescale to the t4 models)

## layer4.1

| group | epsilon | run | condition | count | comparison | TopK error, k = 16 |
| --- | --- | --- | --- | --- | --- | --- |
| t4 | 0 | 0 | raw | 53.98 | 194.86 |  |
| t4 | 0 | 0 | rescale | 54.35 | 194.86 | 0.0192 |
| t4 | 0 | 0 | standardize | 200.76 | 296.54 | 0.0206 |
| t4 | 0 | 1 | raw | 54.89 | 195.69 |  |
| t4 | 0 | 1 | rescale | 55.24 | 195.69 | 0.0196 |
| t4 | 0 | 1 | standardize | 195.41 | 302.31 | 0.0211 |
| t4 | 0 | 2 | raw | 53.70 | 195.63 |  |
| t4 | 0 | 2 | rescale | 53.45 | 195.63 | 0.0192 |
| t4 | 0 | 2 | standardize | 192.77 | 294.36 | 0.0202 |
| t4 | 0 | 3 | raw | 51.38 | 186.60 |  |
| t4 | 0 | 3 | rescale | 51.61 | 186.60 | 0.0183 |
| t4 | 0 | 3 | standardize | 177.76 | 280.76 | 0.0195 |
| t4 | 0 | 4 | raw | 51.35 | 188.79 |  |
| t4 | 0 | 4 | rescale | 51.67 | 188.79 | 0.0184 |
| t4 | 0 | 4 | standardize | 183.06 | 291.02 | 0.0199 |
| adversarial | 0.01 | 0 | raw | 188.56 | 361.20 |  |
| adversarial | 0.01 | 0 | rescale | 174.88 | 361.20 | 0.0656 |
| adversarial | 0.01 | 0 | standardize | 534.01 | 632.76 | 0.0744 |
| adversarial | 0.01 | 1 | raw | 184.77 | 364.75 |  |
| adversarial | 0.01 | 1 | rescale | 169.98 | 364.75 | 0.0634 |
| adversarial | 0.01 | 1 | standardize | 523.45 | 624.09 | 0.0727 |
| adversarial | 0.01 | 2 | raw | 170.05 | 357.83 |  |
| adversarial | 0.01 | 2 | rescale | 159.10 | 357.83 | 0.0575 |
| adversarial | 0.01 | 2 | standardize | 493.58 | 581.83 | 0.0630 |
| adversarial | 0.01 | 3 | raw | 201.13 | 371.58 |  |
| adversarial | 0.01 | 3 | rescale | 182.66 | 371.58 | 0.0679 |
| adversarial | 0.01 | 3 | standardize | 549.77 | 623.43 | 0.0764 |
| adversarial | 0.01 | 4 | raw | 172.75 | 357.24 |  |
| adversarial | 0.01 | 4 | rescale | 158.72 | 357.24 | 0.0595 |
| adversarial | 0.01 | 4 | standardize | 510.43 | 583.84 | 0.0642 |
| adversarial | 0.02 | 0 | raw | 240.90 | 411.83 |  |
| adversarial | 0.02 | 0 | rescale | 221.08 | 411.83 | 0.0666 |
| adversarial | 0.02 | 0 | standardize | 555.15 | 624.91 | 0.0754 |
| adversarial | 0.02 | 1 | raw | 267.03 | 423.87 |  |
| adversarial | 0.02 | 1 | rescale | 244.80 | 423.87 | 0.0764 |
| adversarial | 0.02 | 1 | standardize | 580.24 | 638.63 | 0.0857 |
| adversarial | 0.02 | 2 | raw | 287.34 | 432.19 |  |
| adversarial | 0.02 | 2 | rescale | 263.49 | 432.19 | 0.0780 |
| adversarial | 0.02 | 2 | standardize | 602.18 | 636.02 | 0.0887 |
| adversarial | 0.02 | 3 | raw | 236.23 | 416.10 |  |
| adversarial | 0.02 | 3 | rescale | 217.32 | 416.10 | 0.0646 |
| adversarial | 0.02 | 3 | standardize | 543.64 | 633.13 | 0.0743 |
| adversarial | 0.02 | 4 | raw | 239.72 | 411.12 |  |
| adversarial | 0.02 | 4 | rescale | 218.04 | 411.12 | 0.0686 |
| adversarial | 0.02 | 4 | standardize | 566.48 | 636.30 | 0.0799 |
| adversarial | 0.03 | 0 | raw | 294.17 | 448.42 |  |
| adversarial | 0.03 | 0 | rescale | 268.62 | 448.42 | 0.0735 |
| adversarial | 0.03 | 0 | standardize | 614.38 | 660.40 | 0.0897 |
| adversarial | 0.03 | 1 | raw | 305.32 | 462.76 |  |
| adversarial | 0.03 | 1 | rescale | 285.05 | 462.76 | 0.0739 |
| adversarial | 0.03 | 1 | standardize | 608.93 | 654.45 | 0.0919 |
| adversarial | 0.03 | 2 | raw | 334.66 | 473.81 |  |
| adversarial | 0.03 | 2 | rescale | 310.24 | 473.81 | 0.0782 |
| adversarial | 0.03 | 2 | standardize | 606.41 | 639.93 | 0.0921 |
| adversarial | 0.03 | 3 | raw | 350.33 | 476.72 |  |
| adversarial | 0.03 | 3 | rescale | 322.83 | 476.72 | 0.0865 |
| adversarial | 0.03 | 3 | standardize | 630.24 | 655.39 | 0.1019 |
| adversarial | 0.03 | 4 | raw | 306.70 | 455.58 |  |
| adversarial | 0.03 | 4 | rescale | 281.20 | 455.58 | 0.0773 |
| adversarial | 0.03 | 4 | standardize | 624.00 | 662.27 | 0.0942 |
| ncsa | 0 | 0 | raw | 55.93 | 199.73 |  |
| ncsa | 0 | 0 | rescale | 55.83 | 199.73 | 0.0205 |
| ncsa | 0 | 0 | standardize | 192.43 | 294.75 | 0.0208 |
| ncsa | 0 | 1 | raw | 51.11 | 188.17 |  |
| ncsa | 0 | 1 | rescale | 51.46 | 188.17 | 0.0190 |
| ncsa | 0 | 1 | standardize | 195.01 | 297.14 | 0.0205 |
| ncsa | 0 | 2 | raw | 50.09 | 182.83 |  |
| ncsa | 0 | 2 | rescale | 50.73 | 182.83 | 0.0181 |
| ncsa | 0 | 2 | standardize | 180.42 | 279.17 | 0.0193 |
