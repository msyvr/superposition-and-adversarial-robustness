# Set (a), resnet50, stage layer1: week 5 C3

| l2 ε | top-1 % | mean norm | count raw | count rescale | count standardize | TopK std k=8 / 16 / 32 | TopK rescale k=8 / 16 / 32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 76.22 | 3.9112 | 225.39 | 225.39 | 370.54 | 0.2393 / 0.1611 / 0.0935 | 0.2378 / 0.1588 / 0.0919 |
| 1 | 70.75 | 3.7333 | 189.83 | 191.01 | 368.59 | 0.1697 / 0.1095 / 0.0621 | 0.1600 / 0.1046 / 0.0599 |
| 3 | 62.95 | 3.8922 | 168.62 | 168.14 | 346.87 | 0.1504 / 0.0950 / 0.0550 | 0.1371 / 0.0871 / 0.0503 |
| 5 | 56.67 | 3.4656 | 166.18 | 171.73 | 347.21 | 0.1456 / 0.0919 / 0.0523 | 0.1298 / 0.0821 / 0.0474 |

## decision.py slopes (four models and no seeds: descriptions)

No direction is registered at this stage (docs/prereg.md, December 15), so these slopes describe the series; they are not within-series outcomes.

| measure | P | G | R_P | R_G | Δ | norm ratio |
| --- | --- | --- | --- | --- | --- | --- |
| count | count_raw | count_rescale | -0.0484 [-0.1267, +0.0299] | -0.0444 [-0.1295, +0.0407] | -0.0040 [-0.0154, +0.0073] | 0.8861 |
| topk | topk_standardize_k16 | topk_rescale_k16 | -0.0738 [-0.2295, +0.0819] | -0.0841 [-0.2473, +0.0791] | +0.0103 [+0.0026, +0.0179] | 0.8861 |

GPU: NVIDIA A100-SXM4-40GB. Two seeds per value (config.toml [seeds] autoencoder s1, s2).
