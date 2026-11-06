# Week 4 C5 (secondary): decision.py on set (b), layer2.1 (ε = 0 baseline: t4 models)

Role: C5: secondary result. Status: secondary (B2 rechecks the primary only).

Slopes on ε of each condition's values normalized by its own ε = 0 mean; 95% t intervals, 10 degrees of freedom. Δ is the slope of the per-model difference P - G.

| measure | P | G | R_P | R_G | Δ | norm ratio | outcome | share Δ/R_P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +0.217 [-1.062, +1.496] | -0.793 [-2.429, +0.842] | +1.011 [+0.385, +1.636] | 1.5586 | **not reproduced** |  |
| TopK error, k = 16 | standardize | rescale | | | | | not yet measured | |

GPU: NVIDIA A100-SXM4-40GB, NVIDIA A100-SXM4-80GB. Figure: c5_slopes_layer2.1_t4_ref.png. Per-model values: c5_values_layer2.1_t4_ref.csv.
