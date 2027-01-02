# Week 5 C3: set (a) robustness readouts and earlier stages

Two parts, for set (a)'s four released robust ImageNet ResNet-50s (ℓ2 ε = 0, 1, 3, 5) on the 10,000-image validation
subset (week 3 C5), loaded and preprocessed as week 3 C6:

1. **Robustness readouts** (`set_a_robustness.py`, this folder): accuracy clean, under Gaussian noise and under a
   PGD-20 attack. Done; below.
2. **Earlier stages** (`scripts/set_a/week3_c6/set_a_measure.py --stage layer3|layer2|layer1`): the count and the TopK
   error at layer1–3, the TopK error on a fixed 490,000-row sample (docs/prereg.md, December 15, #105), with the
   late-decline check and the 150-epoch refits. Done; below.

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

## Earlier stages

The four models at layer3, layer2 and layer1, measured as the December 15 section registers them (#105). The count
uses every row, and TopK uses a fixed 490,000-row sample (row seed 0). Two seeds, k = 8, 16 and 32, and every fit runs
all 50 epochs. Platform: Colab NVIDIA A100-SXM4-40GB, torch 2.11.0+cu130, TF32 off (Colab's Python); code at 1f3f48d.
Per-stage tables: `set_a_resnet50_<stage>_rows490000.{md,json,csv}`.

**No direction is registered at these stages, so the slopes below describe the series. They are not within-series
outcomes, and the reports assign none.** Normalized slopes with 95% t intervals:

| stage | count, R_P (raw) | count, R_G (rescale) | TopK k = 16, R_P (standardize) | TopK k = 16, R_G (rescale) | TopK Δ |
| --- | --- | --- | --- | --- | --- |
| layer3 | −0.091 [−0.199, +0.018] | −0.094 [−0.199, +0.012] | −0.031 [−0.076, +0.013] | −0.034 [−0.086, +0.018] | +0.003 [−0.005, +0.010] |
| layer2 | −0.077 [−0.214, +0.060] | −0.083 [−0.215, +0.049] | −0.073 [−0.229, +0.084] | −0.076 [−0.237, +0.086] | +0.003 [−0.002, +0.008] |
| layer1 | −0.048 [−0.127, +0.030] | −0.044 [−0.129, +0.041] | −0.074 [−0.229, +0.082] | −0.084 [−0.247, +0.079] | +0.010 [+0.003, +0.018] |

- The count falls with ε in its point estimates at every stage, under both P and G, but every interval includes zero.
- TopK error also falls with ε in its point estimates at every stage, and every R_P and R_G interval includes zero.
  At layer1, Δ's interval lies above zero.
- Capped count fits (800 of 800 epochs): layer3 ε 5 standardized, seed 1002; layer1 ε 5 raw, both seeds; layer1 ε 3
  rescaled, seed 1002 (best epoch 797).

### Late-decline check and 150-epoch refits

The December 5 rule, as the December 15 section applies it: refit ε = 0 and ε = 5 for 150 epochs if their k = 16
declines over epochs 41 to 50 differ by more than the seed spread, and the direction could move the interval across
zero (`stage_late_decline.py`). Both conditions held at every stage, so both endpoints were refit in both conditions,
seeds 1001 and 1002, k = 16 (`stage_refit.py`, code at ac7c15c). Each refit's epoch-50 error and first 50 epoch losses
equal the original fit's bit for bit (24 of 24).

| stage | condition | check: (ε 0 − ε 5 decline) / seed spread | check's direction | ε 0 fall, 50→150 | ε 5 fall, 50→150 | ε 5 / ε 0, epoch 50 | ε 5 / ε 0, epoch 150 | ratio moved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| layer3 | standardize | +3.0 | up | −2.75% | −3.27% | 0.8285 | 0.8241 | −0.0045 |
| layer3 | rescale | +6.3 | up | −3.19% | −3.36% | 0.8122 | 0.8108 | −0.0014 |
| layer2 | standardize | −25.6 | down | −2.81% | −4.75% | 0.5691 | 0.5577 | −0.0113 |
| layer2 | rescale | −34.6 | down | −2.92% | −5.07% | 0.5522 | 0.5400 | −0.0122 |
| layer1 | standardize | −35.6 | down | −3.41% | −6.22% | 0.5705 | 0.5539 | −0.0166 |
| layer1 | rescale | −28.5 | down | −3.51% | −6.67% | 0.5171 | 0.5002 | −0.0169 |

- **The 50-epoch slopes stay the readings.** The refits are reported beside them, as the rule asks and as set (b)'s
  refits did (#72, #119).
- **No 150-epoch slope is computed.** ε 1 and ε 3 were not refit, and putting 150-epoch endpoints beside 50-epoch
  middle models produces a spurious result. At layer3 it gives R_P −0.033 [−0.058, −0.008]: the interval excludes
  zero only because the 50-epoch values are divided by a longer-trained ε 0.
- **The ratio ε 5 / ε 0 fell by 0.001 to 0.017 at every stage and in both conditions.** Longer training lowers ε 5's
  error slightly more than ε 0's, which steepens each estimated fall a little. The sign is unchanged.
- **At layer3 the check predicted the direction wrongly.** ε 0's loss declined more over epochs 41 to 50 (3.0 and 6.3
  times the seed spread), so the check pointed up, toward zero. The refit went the other way: ε 5's error fell more
  than ε 0's (−3.27% against −2.75% standardized, −3.36% against −3.19% rescaled), so the ratio dropped. At layer2
  and layer1 the refits moved in the direction the check gave. The check's direction is a diagnostic judgment from
  ten epochs of training loss, and layer3 shows that it can be wrong.

## Files

| File | What it is |
| --- | --- |
| `set_a_robustness.py` | the readouts: clean, noise and PGD-20 accuracy for the four models |
| `set_a_robustness_resnet50.json` | every accuracy, the mean input norm, noise norms, attack settings, seeds, checkpoints' sha256, platform |
| `set_a_robustness_resnet50.csv` / `.md` | the table above |
| `stage_report.py`, `set_a_resnet50_<stage>_rows490000.{json,md,csv}` | each earlier stage's values and descriptive slopes, with no outcome assigned |
| `stage_late_decline.py`, `stage_late_decline_<stage>.{json,md}` | the late-decline check per stage |
| `stage_refit.py`, `stage_refit_<stage>.{json,md}` | the 150-epoch refits of ε 0 and ε 5 per stage |

`scripts/set_a/week3_c6/set_a_measure.py` gains `--stage` (layer1–3; layer4, the default, is week 3 C6 unchanged)
and `--topk-rows` (TopK on a fixed row sample). A sampled fit goes to `topk_<cond>_rows<n>.json` and its report to
`set_a_<arch>_<stage>_rows<n>.*`, so it never replaces, or is skipped because of, an every-row fit at the same stage;
`--report` takes the same `--topk-rows` value. The earlier stages' reports come from `stage_report.py` in this folder
(`--stage layer3 --topk-rows 490000`), which reads the same records and assigns no outcome.
`set_a_measure.py` itself stays as it is on main, since the full-ε execution code is pinned on its hash (#104).

## Running it

On a GPU, from the repository root, `HF_TOKEN` set (and `HF_TOKEN_IMAGENET` if that account has not accepted the
ImageNet terms). On Colab, with Colab's own Python, torch pinned to 2.11.0:

```bash
pip install -q huggingface_hub pyarrow pillow
MPLBACKEND=Agg python scripts/set_a/week5_c3/set_a_robustness.py
```

`--out` writes elsewhere (on Colab, a Google Drive folder survives a runtime reset); `--eps` sets the attack radius.