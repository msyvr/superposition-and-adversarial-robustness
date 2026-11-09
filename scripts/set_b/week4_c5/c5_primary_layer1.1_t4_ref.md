# Week 4 C5 (secondary): decision.py on set (b), layer1.1 (ε = 0 baseline: t4 models)

Role: C5: secondary result. Status: secondary (B2 rechecks the primary only).

Slopes on ε of each condition's values normalized by its own ε = 0 mean; 95% t intervals, 10 degrees of freedom. Δ is the slope of the per-model difference P - G.

| measure | P | G | R_P | R_G | Δ | norm ratio | outcome | share Δ/R_P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | -1.420 [-5.454, +2.613] | -3.835 [-9.235, +1.565] | +2.415 [+0.248, +4.581] | 1.7619 | **not reproduced** |  |
| TopK error, k = 16 | standardize | rescale | | | | | not yet measured | |

GPU: NVIDIA A100-SXM4-40GB, NVIDIA A100-SXM4-80GB. Figure: c5_slopes_layer1.1_t4_ref.png. Per-model values: c5_values_layer1.1_t4_ref.csv.
