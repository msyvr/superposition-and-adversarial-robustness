# Week 4 C5 (secondary): set (b), relu, three T4 baseline models

No directional outcome or scale-share classification is registered for the count at these earlier stages.
Values and intervals are unchanged from the pinned saved computation; only interpretation labels are removed.

Slopes use each condition's own epsilon-zero normalization, 95% t intervals and 10 degrees of freedom.
Delta is the paired per-model raw-minus-rescaled slope.

| measure | P | G | R_P | R_G | Δ | norm ratio, clean (adversarial) | availability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +15.553 [+11.016, +20.090] | +8.734 [+4.886, +12.582] | +6.819 [+4.896, +8.742] | 1.6713 | computed |
| TopK error, k = 16 | standardize | rescale | | | | | not yet measured |

GPU metadata retained: NVIDIA A100-SXM4-40GB, NVIDIA A100-SXM4-80GB.
TopK measurement remains incomplete; no TopK trend is read here.
