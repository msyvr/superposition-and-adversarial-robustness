# Set (a), resnet50, stage layer3: week 5 C3

| l2 ε | top-1 % | mean norm | count raw | count rescale | count standardize | TopK std k=8 / 16 / 32 | TopK rescale k=8 / 16 / 32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 76.22 | 3.8459 | 2421.47 | 2421.47 | 3913.46 | 0.4824 / 0.3767 / 0.2576 | 0.4826 / 0.3809 / 0.2630 |
| 1 | 70.75 | 4.6903 | 1782.61 | 1829.18 | 3133.98 | 0.4286 / 0.3392 / 0.2544 | 0.4282 / 0.3377 / 0.2557 |
| 3 | 62.95 | 5.1556 | 1445.90 | 1400.79 | 2729.34 | 0.4134 / 0.3201 / 0.2431 | 0.4085 / 0.3169 / 0.2431 |
| 5 | 56.67 | 5.0056 | 1218.01 | 1215.47 | 2137.62 | 0.4053 / 0.3121 / 0.2374 | 0.4005 / 0.3094 / 0.2372 |

## decision.py slopes (four models and no seeds: descriptions)

No direction is registered at this stage (docs/prereg.md, December 15), so these slopes describe the series; they are not within-series outcomes.

| measure | P | G | R_P | R_G | Δ | norm ratio |
| --- | --- | --- | --- | --- | --- | --- |
| count | count_raw | count_rescale | -0.0908 [-0.1994, +0.0178] | -0.0936 [-0.1987, +0.0116] | +0.0028 [-0.0167, +0.0223] | 1.3015 |
| topk | topk_standardize_k16 | topk_rescale_k16 | -0.0312 [-0.0759, +0.0135] | -0.0340 [-0.0860, +0.0181] | +0.0028 [-0.0047, +0.0102] | 1.3015 |

GPU: NVIDIA A100-SXM4-40GB. Two seeds per value (config.toml [seeds] autoencoder s1, s2).
