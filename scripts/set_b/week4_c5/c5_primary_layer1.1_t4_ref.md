# Week 4 C5 (secondary): set (b), layer1.1, three T4 baseline models

No directional outcome or scale-share classification is registered for the count at these earlier stages.
Values and intervals are unchanged from the pinned saved computation; only interpretation labels are removed.

Slopes use each condition's own epsilon-zero normalization, 95% t intervals and 10 degrees of freedom.
Delta is the paired per-model raw-minus-rescaled slope.

| measure | P | G | R_P | R_G | Δ | norm ratio, clean (adversarial) | availability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | -1.420 [-5.454, +2.613] | -3.835 [-9.235, +1.565] | +2.415 [+0.248, +4.581] | 1.7619 | computed |
| TopK error, k = 16 | standardize | rescale | | | | | not yet measured |

GPU metadata retained: NVIDIA A100-SXM4-40GB, NVIDIA A100-SXM4-80GB.
TopK measurement remains incomplete; no TopK trend is read here.
