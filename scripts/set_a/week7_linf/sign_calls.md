# Week 7 Z3: the sign calls between model series (docs/prereg.md, December 5, 2026)

Slope across ε of each series' values normalized by its own ε = 0 model, 95% t interval (2 df). P: count raw, TopK standardized (k = 16); G: the global rescale. A sign is supported only if its whole interval excludes zero; a call is unresolved if either interval includes zero, which is not evidence that the signs are equal. Raw slopes are not compared across series (their ε have different units).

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

0 opposite, 2 matching, 6 unresolved, of 8. Separate directional descriptions: not tests of the difference between slopes, not equivalence tests, and not a familywise 95 percent guarantee.

Inputs: `scripts/set_a/week3_c6/set_a_c6_resnet50.json` (sha256 93e758c042a1); `scripts/set_a/week5_resnet18/outcome.json` (sha256 063b8c62ab50); `scripts/set_a/week7_linf/set_a_c6_resnet18_linf.json` (sha256 685af523315e).
