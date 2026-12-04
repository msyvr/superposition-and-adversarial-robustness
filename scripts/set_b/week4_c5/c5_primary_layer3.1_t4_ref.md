# Week 4 C5 (secondary): set (b), layer3.1, three T4 baseline models

No directional outcome or scale-share classification is registered for the count at these earlier stages.
Values and intervals are unchanged from the pinned saved computation; only interpretation labels are removed.

Slopes use each condition's own epsilon-zero normalization, 95% t intervals and 10 degrees of freedom.
Delta is the paired per-model raw-minus-rescaled slope.

| measure | P | G | R_P | R_G | Δ | norm ratio, clean (adversarial) | availability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +2.017 [+1.074, +2.961] | +3.365 [+2.010, +4.719] | -1.347 [-1.975, -0.720] | 1.9920 | computed |
| TopK error, k = 16 | standardize | rescale | | | | | not yet measured |

GPU metadata retained: NVIDIA A100-SXM4-40GB, NVIDIA A100-SXM4-80GB.
TopK measurement remains incomplete; no TopK trend is read here.
