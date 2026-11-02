# What the CL/NCL result is pointing at (Claude, 2026-10-08)

Status: descriptive and post-outcome. Built from GPT's saved validation logits (500 images, 32 noise draws, σ = 0.04). It uses no test images and no new forward passes. Script: `drift_vs_spread.py`. Output: `drift_vs_spread.json`.

## 1. Observation: input noise acts on these networks mostly as a deterministic per-image distortion

Each noise-induced change in the logits is split into two parts:
- the **per-image drift**: the mean over the 32 noise draws;
- the **spread**: the remaining randomness around that mean.

| | clean err | actual err | clean + drift only | clean + spread only | drift share of energy |
|---|---|---|---|---|---|
| CL | 0.454 | 0.544 | 0.530 | 0.459 | 92% |
| NCL | 0.452 | 0.567 | 0.550 | 0.470 | 92% |

Drift alone reproduces about 85% of the error increase in both models. Spread alone does almost nothing.

## 2. Why every prediction so far failed

- **The toy model** corrupts the code with zero-mean random noise, which is pure *spread*.
- **The affine/Jacobian predictor** is first-order, so its noise response is zero-mean, which is also pure *spread*.

Both modelled the part of the corruption that does not matter. The real effect is a second-order, rectification-type *mean shift*. In the toy's own language that is the H(z) term, E[ReLU(a + noise)] ≠ ReLU(a). The toy treated it as only a bias-calibration side effect.

## 3. Why CL vs NCL is not poly vs mono, and what would be

A linear probe is rotation-invariant. "Monosemantic in the coordinate basis" can therefore only affect robustness through something basis-specific: the coordinatewise ReLU, where drift is created.

That gives a mono-vs-poly comparison **inside one network**, with no training-method confound:
- Rank each projector unit by measured class purity (mono-like) vs sharing across classes (poly-like).
- Measure each unit's noise-induced drift.

**Question:** in the same network, do mono-like units drift less (relative to their class signal) than poly-like units? Probes built on matched-size, matched-clean-accuracy subsets of mono-like vs poly-like units then test whether the clean ordering reverses under noise.

This is the real-model version of the project question. It needs feature-level activations under noise, which are not in the current saved files. It would take one bounded cluster job.

## 4. What maths follows

Rebuild the toy with **noise entering before the ReLU**. Then the mean shift, not the variance, drives the risk, and ask when shared storage suffers more drift than separate storage. The mathematics then explains the measured mechanism, rather than arriving first.

## Caveats

- Only σ = 0.04 is saved at this resolution, and that is before the crossing (about 0.08).
- 500 validation images.
- Descriptive only; nothing here was predicted in advance.
