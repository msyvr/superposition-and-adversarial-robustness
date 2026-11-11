# Week 4 C4: decision.py on set (b), layer4.1 (ε = 0 baseline: ncsa models)

Role: A7: reported beside the registered outcome. Status: B2 confirmed (week 4 B2, against 57a25be).

Values: P and G from the ncsa-reference run.

Slopes on ε of each condition's values normalized by its own ε = 0 mean; 95% t intervals, 10 degrees of freedom. Δ is the slope of the per-model difference P - G.

| measure | P | G | R_P | R_G | Δ | norm ratio, clean (adversarial) | outcome | share Δ/R_P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +165.482 [+136.277, +194.686] | +149.347 [+123.661, +175.034] | +16.134 [+11.857, +20.412] | 1.2548 (1.2331) | **remains** | 0.097 |
| TopK error, k = 16 | standardize | rescale | +111.728 [+75.274, +148.182] | +92.703 [+56.680, +128.726] | +19.026 [+13.844, +24.207] | 1.2548 | **not reproduced** |  |

GPU: NVIDIA A100-SXM4-80GB. Figure: c4_slopes_ncsa_ref_same_run.png. Per-model values: c4_values_ncsa_ref_same_run.csv.
