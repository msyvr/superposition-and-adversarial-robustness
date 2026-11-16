# Week 5 C3: set (a) robustness readouts and earlier stages

Two parts, for set (a)'s four released robust ImageNet ResNet-50s (ℓ2 ε = 0, 1, 3, 5) on the 10,000-image validation
subset (week 3 C5), loaded and preprocessed as week 3 C6:

1. **Robustness readouts** (`set_a_robustness.py`, this folder): accuracy clean, under Gaussian noise and under a
   PGD-20 attack. Done; below.
2. **Earlier stages** (`scripts/set_a/week3_c6/set_a_measure.py --stage layer3|layer2|layer1`): the count and the TopK
   error at layer1–3, the TopK error on a fixed 490,000-row sample (the preregistered section on sampled TopK). To come.

## Robustness readouts

Top-1 accuracy (%), and under noise the share of clean accuracy kept (%, in brackets); one model per ε, no intervals:

| Training ℓ2 ε | Clean | σ 0.05 | σ 0.1 | σ 0.2 | σ 0.4 | PGD-20, ℓ2 ε = 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 76.22 | 73.76 (96.8) | 68.96 (90.5) | 57.48 (75.4) | 30.51 (40.0) | 0.03 |
| 1 | 70.75 | 70.37 (99.5) | 66.82 (94.4) | 51.23 (72.4) | 21.21 (30.0) | 9.36 |
| 3 | 62.95 | 62.71 (99.6) | 60.65 (96.3) | 49.52 (78.7) | 19.24 (30.6) | 24.52 |
| 5 | 56.67 | 56.49 (99.7) | 55.14 (97.3) | 46.27 (81.6) | 19.46 (34.3) | 29.36 |

- **Check:** every clean accuracy equals week 3 C6's top-1 for the same model (76.22, 70.75, 62.95, 56.67).
- **PGD-20** separates the models as expected: accuracy rises with training ε, from 0.03 percent (standard model) to
  29.36 percent (ε = 5).
- **Gaussian noise, absolute accuracy:** the standard model is the most accurate at every σ, but it also starts 5 to
  20 points higher clean.
- **Gaussian noise, share of clean accuracy kept:** every robust model keeps more than the standard model through
  σ 0.1; ε = 3 and 5 still keep more at σ 0.2, while ε = 1 keeps less; all three keep less at σ 0.4 (30.0–34.3
  against 40.0 percent).
- **Against set (b)** (week 5 C1, `scripts/set_b/week5_c1/noise_accuracy.md`): there the robust models kept a larger
  share at every σ and were more accurate in absolute terms from σ 0.1 on. Set (a) differs in absolute accuracy from
  σ 0.1 on, and in the share at σ 0.4 (and for ε = 1 at σ 0.2); through σ 0.1 the shares order the models as set
  (b)'s do.
- **Scale of the noise:** the subset's mean ℓ2 norm in [0, 1] pixel space is 195.82, so σ 0.05 is noise of norm
  9.79, about twice the PGD radius (5), yet it costs at most 2.5 points: random noise is a much weaker
  perturbation than an attack of the same size.

**Method.**
- Noise: as week 5 C1. One standard Gaussian draw per image (seed 0), scaled to ℓ2 norm σ × the mean input norm in
  [0, 1] pixel space, added before ImageNet's normalization; not clipped. The same noisy images for every model.
- PGD-20: ℓ2, ε = 5 in [0, 1] pixel space, step 2.5 × ε / 20 = 0.625, random start on the ε sphere (seed 0, the same
  for every model), each step followed by projection onto the ε ball and clipping to [0, 1]; the final iterate is
  scored; model in eval mode.
- Platform: Colab A100-SXM4-80GB, torch 2.11.0+cu130, TF32 off. About 6 minutes for the standard model and up to
  22 minutes per robust model (the attack dominates).

**Reviewed choices:** the attack radius stays ℓ2 ε = 5, as week 5 C3 specifies. The final iterate is scored, while
the robustness library's default scores the best iterate; week 5 C2's methods state this.

## Files

| File | What it is |
| --- | --- |
| `set_a_robustness.py` | the readouts: clean, noise and PGD-20 accuracy for the four models |
| `set_a_robustness_resnet50.json` | every accuracy, the mean input norm, noise norms, attack settings, seeds, checkpoints' sha256, platform |
| `set_a_robustness_resnet50.csv` / `.md` | the table above |

`scripts/set_a/week3_c6/set_a_measure.py` gains `--stage` (layer1–3; layer4, the default, is week 3 C6 unchanged)
and `--topk-rows` (TopK on a fixed row sample). A sampled fit goes to `topk_<cond>_rows<n>.json` and its report to
`set_a_<arch>_<stage>_rows<n>.*`, so it never replaces, or is skipped because of, an every-row fit at the same stage;
`--report` takes the same `--topk-rows` value.

## Running it

On a GPU, from the repository root, `HF_TOKEN` set (and `HF_TOKEN_IMAGENET` if that account has not accepted the
ImageNet terms). On Colab, with Colab's own Python, torch pinned to 2.11.0:

```bash
pip install -q huggingface_hub pyarrow pillow
MPLBACKEND=Agg python scripts/set_a/week5_c3/set_a_robustness.py
```

`--out` writes elsewhere (on Colab, a Google Drive folder survives a runtime reset); `--eps` sets the attack radius.