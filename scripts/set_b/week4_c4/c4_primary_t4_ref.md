# Week 4 C4: decision.py on set (b), layer4.1 (ε = 0 baseline: t4 models)

Role: registered outcome. Status: to be posted once B2 confirms.

Slopes on ε of each condition's values normalized by its own ε = 0 mean; 95% t intervals, 10 degrees of freedom. Δ is the slope of the per-model difference P - G.

| measure | P | G | R_P | R_G | Δ | norm ratio, clean (adversarial) | outcome | share Δ/R_P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +157.876 [+129.722, +186.030] | +142.796 [+118.026, +167.565] | +15.080 [+11.076, +19.085] | 1.2508 (1.2291) | **remains** | 0.096 |
| TopK error, k = 16 | standardize | rescale | +108.959 [+73.646, +144.272] | +92.514 [+56.444, +128.585] | +16.444 [+11.360, +21.528] | 1.2508 | **not reproduced** (pending: B2's convergence check) |  |

GPU: NVIDIA A100-SXM4-80GB. Figure: c4_slopes_t4_ref.png. Per-model values: c4_values_t4_ref.csv.
