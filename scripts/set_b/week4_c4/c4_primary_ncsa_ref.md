# Week 4 C4: decision.py on set (b), layer4.1 (ε = 0 baseline: ncsa models)

Role: A7: reported beside the registered outcome. Status: B2 confirmed (week 4 B2, against 57a25be).

Values: P for the epsilon > 0 models from C1's registered values (t4_ref), P for the NCSA models from their own fits, G from the NCSA-reference run.

Slopes on ε of each condition's values normalized by its own ε = 0 mean; 95% t intervals, 10 degrees of freedom. Δ is the slope of the per-model difference P - G.

| measure | P | G | R_P | R_G | Δ | norm ratio, clean (adversarial) | outcome | share Δ/R_P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +164.384 [+134.754, +194.015] | +149.347 [+123.661, +175.034] | +15.037 [+10.472, +19.602] | 1.2548 (1.2331) | **remains** | 0.091 |
| TopK error, k = 16 | standardize | rescale | +111.979 [+75.537, +148.421] | +92.703 [+56.680, +128.726] | +19.276 [+14.162, +24.391] | 1.2548 | **not reproduced** |  |

GPU: NVIDIA A100-SXM4-80GB. Figure: c4_slopes_ncsa_ref.png. Per-model values: c4_values_ncsa_ref.csv.
