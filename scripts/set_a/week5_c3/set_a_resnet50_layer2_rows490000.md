# Set (a), resnet50, stage layer2: week 5 C3

| l2 ε | top-1 % | mean norm | count raw | count rescale | count standardize | TopK std k=8 / 16 / 32 | TopK rescale k=8 / 16 / 32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 76.22 | 4.2167 | 680.54 | 680.54 | 873.21 | 0.4005 / 0.3045 / 0.2074 | 0.3947 / 0.3001 / 0.2057 |
| 1 | 70.75 | 5.0065 | 471.35 | 475.85 | 789.82 | 0.2851 / 0.2042 / 0.1408 | 0.2772 / 0.1983 / 0.1377 |
| 3 | 62.95 | 4.8340 | 424.08 | 409.50 | 768.59 | 0.2601 / 0.1842 / 0.1266 | 0.2533 / 0.1766 / 0.1226 |
| 5 | 56.67 | 4.7638 | 373.94 | 357.41 | 753.85 | 0.2498 / 0.1733 / 0.1183 | 0.2415 / 0.1657 / 0.1152 |

## decision.py slopes (four models and no seeds: descriptions)

No direction is registered at this stage (docs/prereg.md, December 15), so these slopes describe the series; they are not within-series outcomes.

| measure | P | G | R_P | R_G | Δ | norm ratio |
| --- | --- | --- | --- | --- | --- | --- |
| count | count_raw | count_rescale | -0.0771 [-0.2140, +0.0598] | -0.0833 [-0.2152, +0.0486] | +0.0062 [-0.0034, +0.0158] | 1.1297 |
| topk | topk_standardize_k16 | topk_rescale_k16 | -0.0725 [-0.2290, +0.0840] | -0.0757 [-0.2369, +0.0856] | +0.0031 [-0.0019, +0.0082] | 1.1297 |

GPU: NVIDIA A100-SXM4-40GB. Two seeds per value (config.toml [seeds] autoencoder s1, s2).
