# Week 5 C5: decision.py on set (b), layer4.1 (ε = 0 baseline: t4 models)

Role: registered outcome (five runs). Status: to be posted once B2 confirms.

Values: P from the t4-reference run, G from the five-run t4x5-reference run.

Slopes on ε of each condition's values normalized by its own ε = 0 mean; 95% t intervals, 18 degrees of freedom. Δ is the slope of the per-model difference P - G.

| measure | P | G | R_P | R_G | Δ | norm ratio, clean (adversarial) | outcome | share Δ/R_P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +163.270 [+143.690, +182.850] | +147.834 [+130.489, +165.178] | +15.436 [+12.572, +18.300] | 1.2656 (1.2434) | **remains** | 0.095 |
| TopK error, k = 16 | standardize | rescale | +114.311 [+89.790, +138.832] | +97.074 [+72.027, +122.121] | +17.237 [+13.846, +20.629] | 1.2656 | **not reproduced** (pending: B2's convergence check) |  |

GPU: NVIDIA A100-SXM4-80GB. Figure: c4_slopes_t4x5_ref.png. Per-model values: c4_values_t4x5_ref.csv.
