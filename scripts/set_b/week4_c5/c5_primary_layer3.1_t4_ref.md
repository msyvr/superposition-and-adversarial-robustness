# Week 4 C5 (secondary): decision.py on set (b), layer3.1 (ε = 0 baseline: t4 models)

Role: C5: secondary result. Status: secondary (B2 rechecks the primary only).

Slopes on ε of each condition's values normalized by its own ε = 0 mean; 95% t intervals, 10 degrees of freedom. Δ is the slope of the per-model difference P - G.

| measure | P | G | R_P | R_G | Δ | norm ratio | outcome | share Δ/R_P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +2.017 [+1.074, +2.961] | +3.365 [+2.010, +4.719] | -1.347 [-1.975, -0.720] | 1.9920 | **remains** | -0.668 |
| TopK error, k = 16 | standardize | rescale | | | | | not yet measured | |

GPU: NVIDIA A100-SXM4-40GB, NVIDIA A100-SXM4-80GB. Figure: c5_slopes_layer3.1_t4_ref.png. Per-model values: c5_values_layer3.1_t4_ref.csv.
