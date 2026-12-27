# Week 9 B1: second check of the comparisons' outcomes

293 of 293 checks pass. Each value is recomputed from the committed files with this script's own arithmetic and compared with the committed one (tolerance 1e-12 + 1e-09 × the committed value).

| comparison | measure | condition | series A | series B | call |
| --- | --- | --- | --- | --- | --- |
| capacity | count | P | ResNet-18 ℓ2: +0.0002 [-0.0220, +0.0224] (unresolved) | ResNet-50 ℓ2: +0.0444 [-0.0186, +0.1074] (unresolved) | **unresolved** |
| capacity | count | G | ResNet-18 ℓ2: +0.0013 [-0.0173, +0.0199] (unresolved) | ResNet-50 ℓ2: +0.0572 [+0.0183, +0.0961] (positive) | **unresolved** |
| capacity | topk | P | ResNet-18 ℓ2: -0.0249 [-0.0473, -0.0025] (negative) | ResNet-50 ℓ2: -0.0057 [-0.0463, +0.0348] (unresolved) | **unresolved** |
| capacity | topk | G | ResNet-18 ℓ2: -0.0263 [-0.0463, -0.0063] (negative) | ResNet-50 ℓ2: -0.0042 [-0.0462, +0.0377] (unresolved) | **unresolved** |
| perturbation model | count | P | ResNet-18 ℓ∞: +0.0003 [-0.0109, +0.0115] (unresolved) | ResNet-18 ℓ2: +0.0002 [-0.0220, +0.0224] (unresolved) | **unresolved** |
| perturbation model | count | G | ResNet-18 ℓ∞: +0.0002 [-0.0145, +0.0149] (unresolved) | ResNet-18 ℓ2: +0.0013 [-0.0173, +0.0199] (unresolved) | **unresolved** |
| perturbation model | topk | P | ResNet-18 ℓ∞: -0.0249 [-0.0302, -0.0195] (negative) | ResNet-18 ℓ2: -0.0249 [-0.0473, -0.0025] (negative) | **matching** |
| perturbation model | topk | G | ResNet-18 ℓ∞: -0.0265 [-0.0328, -0.0202] (negative) | ResNet-18 ℓ2: -0.0263 [-0.0463, -0.0063] (negative) | **matching** |

0 opposite, 2 matching, 6 unresolved, of 8.

| what is checked | checks | pass |
| --- | --- | --- |
| model values | 108 | 108 |
| interval | 54 | 54 |
| norm ratio | 6 | 6 |
| within-series outcome | 12 | 12 |
| calls file | 59 | 59 |
| sign | 16 | 16 |
| call | 8 | 8 |
| tally | 1 | 1 |
| late decline | 29 | 29 |

Largest numerical difference: 1.39e-17.

Not checked:

- The ResNet-18 ℓ∞ series has no committed per-seed file, so its model values are checked against its CSV only.
- No per-epoch loss is committed for the ℓ∞ fits, so the late-decline check starts from the recorded declines.
- Each model's value is taken as committed: no checkpoint is loaded and no autoencoder is refitted.
