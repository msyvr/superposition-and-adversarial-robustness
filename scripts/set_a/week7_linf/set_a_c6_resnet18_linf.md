# Set (a), resnet18, deepest stage (layer4): week 7 Z2, the l-inf series

| l∞ ε (/255) | top-1 % | mean norm | count raw | count rescale | count standardize | TopK std k=8 / 16 / 32 | TopK rescale k=8 / 16 / 32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 70.08 | 35.0692 | 699.14 | 699.14 | 899.01 | 0.3143 / 0.2578 / 0.2014 | 0.3111 / 0.2548 / 0.1987 |
| 1 | 63.67 | 33.1709 | 719.66 | 728.76 | 903.37 | 0.3032 / 0.2514 / 0.2009 | 0.2991 / 0.2477 / 0.1978 |
| 4 | 52.97 | 29.7765 | 716.82 | 714.81 | 896.17 | 0.2792 / 0.2291 / 0.1822 | 0.2737 / 0.2240 / 0.1780 |
| 8 | 42.47 | 26.3760 | 708.00 | 711.69 | 888.68 | 0.2571 / 0.2070 / 0.1635 | 0.2510 / 0.2012 / 0.1587 |

## decision.py (four models and no seeds: read as a trend)

| measure | P | G | R_P | R_G | Δ | norm ratio | outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| count | count_raw | count_rescale | +0.0003 [-0.0109, +0.0115] | +0.0002 [-0.0145, +0.0149] | +0.0002 [-0.0057, +0.0061] | 0.7521 | not reproduced (trend) |
| topk | topk_standardize_k16 | topk_rescale_k16 | -0.0249 [-0.0302, -0.0195] | -0.0265 [-0.0328, -0.0202] | +0.0016 [+0.0005, +0.0027] | 0.7521 | remains (trend) |

GPU: NVIDIA A100-SXM4-80GB. Two seeds per value (config.toml [seeds] autoencoder s1, s2).
