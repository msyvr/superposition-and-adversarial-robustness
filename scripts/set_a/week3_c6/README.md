# Week 3 C6: set (a), four models, deepest stage

The four released MadryLab ImageNet ResNet-50s (ℓ2 ε = 0, 1, 3, 5) on the 10,000-image validation subset (week 3 C5),
at the deepest stage (layer4's output, 2,048 channels × 7 × 7): activation statistics, the count in all three
conditions (the global rescale to the ε = 0 model's mean norm), the TopK error at k = 8, 16 and 32 (standardized and
globally rescaled), two seeds each; then decision.py. Four models and no seeds, so the outcome is read as a trend.

## Result

| ℓ2 ε | Top-1 % | Mean norm | Count raw | Count rescale | Count standardize | TopK std k = 8 / 16 / 32 | TopK rescale k = 8 / 16 / 32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 76.22 | 35.2811 | 1296.92 | 1296.92 | 7067.12 | 0.2808 / 0.1992 / 0.1548 | 0.2670 / 0.1908 / 0.1474 |
| 1 | 70.75 | 38.0825 | 1461.33 | 1442.58 | 7014.38 | 0.2999 / 0.2114 / 0.1679 | 0.2869 / 0.2032 / 0.1609 |
| 3 | 62.95 | 37.1911 | 1442.86 | 1587.56 | 6710.78 | 0.2992 / 0.2049 / 0.1618 | 0.2864 / 0.1974 / 0.1555 |
| 5 | 56.67 | 36.1475 | 1640.56 | 1681.75 | 6421.02 | 0.2927 / 0.1971 / 0.1539 | 0.2816 / 0.1903 / 0.1480 |

The ε = 0 model is the rescale's reference, so its raw and rescaled counts are equal. Top-1 accuracy falls with ε and
agrees within about half a point with the published clean accuracies of these checkpoints on the full 50,000-image
validation set, as expected for a 10,000-image subset: a check that every checkpoint loaded correctly.

| ℓ2 ε | 0 | 1 | 3 | 5 |
| --- | --- | --- | --- | --- |
| Top-1 %, this subset | 76.22 | 70.75 | 62.95 | 56.67 |
| Top-1 %, published ([Salman et al. 2020](https://papers.neurips.cc/paper_files/paper/2020/file/24357dd085d2c4b1a88a7e0692e60294-Supplemental.pdf), supplementary Table 3) | 75.80 | 70.43 | 62.83 | 56.13 |

**decision.py** (slopes of the normalized values on ε, 95% t intervals with 2 degrees of freedom):

| Measure | P | G | R_P | R_G | Δ | Norm ratio | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +0.0444 [−0.0186, +0.1074] | +0.0572 [+0.0183, +0.0961] | −0.0128 [−0.0795, +0.0539] | 1.0246 | not reproduced (trend) |
| TopK error, k = 16 | standardize | rescale | −0.0057 [−0.0463, +0.0348] | −0.0042 [−0.0462, +0.0377] | −0.0015 [−0.0029, −0.0001] | 1.0246 | not reproduced (trend) |

Both R_P intervals include zero, so neither published sign is reproduced as a trend. The norm ratio (ε = 5 over ε = 0
mean norm) is 1.0246.So set (a)'s robust models are barely larger than the standard one (2.5 percent), yet the raw count still rises, from
1296.92 at ε = 0 to 1640.56 at ε = 5 (27 percent); with four models (2 degrees of freedom) the trend interval
includes zero.

## Method

- **Models:** `madrylab/robust-imagenet-models`, `resnet50_l2_eps{0,1,3,5}.ckpt` at revision
  `3f04ac96136001cfe402022100728124cbe3fac5`; the weights under `module.model.` loaded into torchvision's ResNet-50
  (strict). Each file's sha256 is in `stats.json`.
- **Images:** the 10,000 IDs in `scripts/set_a/week3_c5/imagenet_val_subset.csv`, read from ILSVRC/imagenet-1k's
  validation parquet at the subset's recorded revision; resize 256, center crop 224, ImageNet mean and std.
- **Count:** `count.measure_count`, seeds 1001 and 1002, clean inputs; rescale to the ε = 0 model's clean mean norm.
- **TopK:** `topk.model_topk` (`topk.py 2026-11-03 v2`, all 50 epochs), every row (490,000), seeds 1001 and 1002.
- **Platform:** Colab A100-SXM4-80GB with High-RAM, TF32 off. Each result file records the GPU and torch version.

## Files

| File | What it is |
| --- | --- |
| `set_a_stats.py` | loading, preprocessing and the subset's images (shared helpers); on its own, statistics and accuracy |
| `set_a_measure.py` | the measurement (uploads each result to Hugging Face, `set_a_c6/resnet50/eps_<e>/layer4/`) and `--report` |
| `set_a_c6_resnet50.csv` / `.json` / `.md` | the values above, the intervals and outcomes, the GPU |
| `export_fits.py` | copies the per-seed values and the k = 16 fits' per-epoch losses from Hugging Face into the two files below |
| `set_a_c6_resnet50_per_seed.csv` | every fit: the count per seed and condition; the TopK error per seed, condition and k, with epochs run, the 1 percent rule's epoch and dead latents |
| `set_a_c6_resnet50_topk_k16_epochs.json` | the k = 16 fits' per-epoch losses, auxiliary losses, dead latents and scores (week 5 B2's late-decline check) |

## Running it

On a GPU with High-RAM, from the repository root, with `HF_TOKEN` (writes the results) and, if that token's account
has not accepted the ImageNet terms, `HF_TOKEN_IMAGENET` (a read token that has):

```bash
uv run --with torchvision --with huggingface_hub --with pyarrow --with pillow --with scipy \
    python scripts/set_a/week3_c6/set_a_measure.py
uv run --with huggingface_hub --with scipy python scripts/set_a/week3_c6/set_a_measure.py --report
```

A rerun skips finished files. `--arch resnet18` is C7's repeat, needed only if P2 fails on ResNet-50 (it did not).
