# Week 5 C5: decision.py on set (b), layer4.1 (ε = 0 baseline: ncsa models)

Role: A7: reported beside the registered outcome. Status: to be posted once B2 confirms.

Values: P for the epsilon > 0 models from C1's registered values (t4_ref), P for the NCSA models from their own fits, G from the ncsax5-reference run.

Slopes on ε of each condition's values normalized by its own ε = 0 mean; 95% t intervals, 18 degrees of freedom. Δ is the slope of the per-model difference P - G.

| measure | P | G | R_P | R_G | Δ | norm ratio, clean (adversarial) | outcome | share Δ/R_P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +167.830 [+147.560, +188.100] | +151.679 [+133.804, +169.553] | +16.151 [+13.160, +19.143] | 1.2676 (1.2453) | **remains** | 0.096 |
| TopK error, k = 16 | standardize | rescale | +117.538 [+92.215, +142.861] | +98.032 [+72.831, +123.234] | +19.506 [+16.083, +22.928] | 1.2676 | **not reproduced** (pending: B2's convergence check) |  |

GPU: NVIDIA A100-SXM4-80GB. Figure: c4_slopes_ncsax5_ref.png. Per-model values: c4_values_ncsax5_ref.csv.
