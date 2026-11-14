# Week 5 B3: set (c), robust against non-robust training data (layer4.1)

## The decision rule

Each value is divided by the non-robust group's mean. R_P, R_G and Δ are robust minus non-robust, with Welch 95 percent t intervals across the three seeds per group.

| Measure | P | G | R_P | R_G | Δ | Norm ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +1.5157 [+1.1458, +1.8856] | +1.7338 [+1.3418, +2.1258] | -0.2181 [-0.2739, -0.1622] | 0.8219 | none (no published sign on set (c)) |
| topk | standardize | rescale | +2.1692 [+1.5448, +2.7937] | +1.7932 [+1.5548, +2.0315] | +0.3761 [-0.0141, +0.7662] | 0.8219 | not reproduced |

## Per measure and condition, as measured

| Measure | Condition | Robust (mean) | Non-robust (mean) | Robust − non-robust |
| --- | --- | --- | --- | --- |
| count | raw | 63.13 | 25.10 | +38.04 [+28.76, +47.32] |
| count | rescale | 66.60 | 24.36 | +42.24 [+32.69, +51.79] |
| count | standardize | 226.80 | 67.77 | +159.03 [+102.36, +215.69] |
| comparison | raw | 206.97 | 69.01 | +137.96 [+124.52, +151.39] |
| comparison | rescale | 206.97 | 69.01 | +137.96 [+124.52, +151.39] |
| comparison | standardize | 328.38 | 106.79 | +221.60 [+178.90, +264.30] |
| topk_k8 | standardize | 0.0414 | 0.0118 | +0.0295 [+0.0192, +0.0398] |
| topk_k8 | rescale | 0.0309 | 0.0110 | +0.0199 [+0.0166, +0.0232] |
| topk_k16 | standardize | 0.0261 | 0.0082 | +0.0178 [+0.0127, +0.0230] |
| topk_k16 | rescale | 0.0223 | 0.0080 | +0.0143 [+0.0124, +0.0162] |
| topk_k32 | standardize | 0.0131 | 0.0047 | +0.0084 [+0.0062, +0.0106] |
| topk_k32 | rescale | 0.0122 | 0.0042 | +0.0080 [+0.0065, +0.0095] |

decision.py: SHA-256 `fdc20e233a51`, the version merged in #63 (`03b4077`).
