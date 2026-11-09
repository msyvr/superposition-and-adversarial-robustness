# Set (a), resnet50, deepest stage (layer4): week 3 C6

| l2 ε | top-1 % | mean norm | count raw | count rescale | count standardize | TopK std k=8 / 16 / 32 | TopK rescale k=8 / 16 / 32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 76.22 | 35.2811 | 1296.92 | 1296.92 | 7067.12 | 0.2808 / 0.1992 / 0.1548 | 0.2670 / 0.1908 / 0.1474 |
| 1 | 70.75 | 38.0825 | 1461.33 | 1442.58 | 7014.38 | 0.2999 / 0.2114 / 0.1679 | 0.2869 / 0.2032 / 0.1609 |
| 3 | 62.95 | 37.1911 | 1442.86 | 1587.56 | 6710.78 | 0.2992 / 0.2049 / 0.1618 | 0.2864 / 0.1974 / 0.1555 |
| 5 | 56.67 | 36.1475 | 1640.56 | 1681.75 | 6421.02 | 0.2927 / 0.1971 / 0.1539 | 0.2816 / 0.1903 / 0.1480 |

## decision.py (four models and no seeds: read as a trend)

| measure | P | G | R_P | R_G | Δ | norm ratio | outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| count | count_raw | count_rescale | +0.0444 [-0.0186, +0.1074] | +0.0572 [+0.0183, +0.0961] | -0.0128 [-0.0795, +0.0539] | 1.0246 | not reproduced (trend) |
| topk | topk_standardize_k16 | topk_rescale_k16 | -0.0057 [-0.0463, +0.0348] | -0.0042 [-0.0462, +0.0377] | -0.0015 [-0.0029, -0.0001] | 1.0246 | not reproduced (trend) |

GPU: NVIDIA A100-SXM4-80GB. Two seeds per value (config.toml [seeds] autoencoder s1, s2).
