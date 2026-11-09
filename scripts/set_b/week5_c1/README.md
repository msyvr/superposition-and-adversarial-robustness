# Week 5 C1: set (b) robustness readouts

Accuracy under Gaussian noise for set (b)'s twelve CIFAR-10 ResNet-18s, beside week 4 C2's PGD-20 accuracy: a second,
attack-free readout of how robust each model is.

## Result

Top-1 accuracy (%) on the 10,000 CIFAR-10 test images, mean over the three runs per ε (per-model values in
`noise_accuracy.md` and `.csv`). Noise of ℓ2 norm σ × the mean input norm (29.0994); PGD-20 is ℓ∞ ε = 0.03, copied from
week 4 C2.

| training ε | clean | σ 0.05 | σ 0.1 | σ 0.2 | σ 0.4 | PGD-20 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 88.95 | 82.90 | 62.95 | 25.72 | 13.73 | 0.00 |
| 0.01 | 84.51 | 84.28 | 83.39 | 75.43 | 44.67 | 24.57 |
| 0.02 | 80.91 | 80.80 | 80.04 | 73.99 | 50.22 | 34.39 |
| 0.03 | 78.15 | 78.14 | 77.33 | 72.38 | 51.73 | 37.29 |

- The ε = 0 models lose most of their accuracy under noise (25.72% at σ 0.2); every adversarially trained model keeps
  72–75% there.
- Up to σ 0.2 the ε = 0.01 models are the most accurate, mostly because their clean accuracy is highest among the
  adversarial models. At σ 0.4 accuracy rises with ε (44.67, 50.22, 51.73), the same order as PGD-20.
- σ 0.05 is noise of ℓ2 norm 1.45, about the largest ℓ2 size of an ℓ∞ 0.03 perturbation (0.03 × √3072 ≈ 1.66).
  Random noise of that size costs the adversarial models almost nothing (at most 0.23 points); PGD-20 costs them
  41–60 points.
- Check: every model's clean accuracy equals its clean accuracy in week 4 C2's `manipulation_check.json`.

## Method

- **Models:** T4 ε = 0 (`week2_c1/…`) and ε = 0.01, 0.02, 0.03 (`set_b/…`), runs 0–2 (training seeds 42–44), from
  `algoverse-iua/week2-c1-checkpoints`, loaded with Bereska et al.'s code at `acd8e77`, as week 4 C1.
- **Images:** the 10,000 CIFAR-10 test images in week 4's order (seed 42), as the authors' loader gives them:
  [3, 32, 32] in [0, 1], the space the PGD ε is defined in.
- **Noise:** the mean ℓ2 norm of the 10,000 images (29.0994) is computed once. Each image gets one standard Gaussian
  draw (seed 0), scaled to ℓ2 norm σ × 29.0994 for each σ, and added to the image. Nothing is clipped. The same noisy
  images go to every model.
- **PGD-20:** not recomputed; copied from `scripts/set_b/week4_c2/manipulation_check.json`.
- **Platform:** Colab A100-SXM4-80GB, torch 2.11.0+cu130, TF32 off.

**Choices for the reviewer:** the noise space ([0, 1] pixels, the model's input), no clipping to [0, 1], and one draw
per image scaled to each σ (so the σ levels differ only in size, not direction).

## Files

| File | What it is |
| --- | --- |
| `noise_robustness.py` | computes the accuracies and writes the files below |
| `noise_accuracy.json` | every model's accuracies, the mean input norm, the noise norms, seeds, platform |
| `noise_accuracy.csv` | the per-model table |
| `noise_accuracy.md` | per-model and mean tables |

## Running it

From the repository root, on a GPU, with `HF_TOKEN` set. On Colab, with torch pinned to 2.11.0 in Colab's own Python
(`uv run` would build a fresh environment with the latest torch):

```bash
pip install -q nnsight huggingface_hub
MPLBACKEND=Agg python scripts/set_b/week5_c1/noise_robustness.py
```

`MPLBACKEND=Agg` is needed because the authors' loader imports matplotlib, which rejects Colab's inline backend.
Elsewhere: `uv run --with torchvision --with nnsight --with huggingface_hub python scripts/set_b/week5_c1/noise_robustness.py`.
A run takes a few minutes.
