# Week 4 C5 (secondary): decision.py on set (b), relu (ε = 0 baseline: t4 models)

Role: C5: secondary result. Status: secondary (B2 rechecks the primary only).

Slopes on ε of each condition's values normalized by its own ε = 0 mean; 95% t intervals, 10 degrees of freedom. Δ is the slope of the per-model difference P - G.

| measure | P | G | R_P | R_G | Δ | norm ratio | outcome | share Δ/R_P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +15.553 [+11.016, +20.090] | +8.734 [+4.886, +12.582] | +6.819 [+4.896, +8.742] | 1.6713 | **remains** | 0.438 |
| TopK error, k = 16 | standardize | rescale | | | | | not yet measured | |

GPU: NVIDIA A100-SXM4-40GB, NVIDIA A100-SXM4-80GB. Figure: c5_slopes_relu_t4_ref.png. Per-model values: c5_values_relu_t4_ref.csv.
