# Week 2 C2: activation extraction

For each of the three ε = 0 models from week 2 C1, extracts the activations at the five stages for ResNet-18 
(`relu`, `layer1.1`, `layer2.1`, `layer3.1`, `layer4.1`) on the 10,000 CIFAR-10 test images, with spatial positions 
as rows, and records each stage's mean, per-channel standard deviation and mean
norm. The activations are recomputed when needed and never saved.

## Files

| File | Description |
| --- | --- |
| `week2-c2.ipynb` | the extraction notebook (cells described below) |
| `run_0/`, `run_1/`, `run_2/` | each model's `activation_stats.json`, written by the notebook |
| `c2_stats_export.py` | writes the two CSVs from those JSON files |
| `activation_stats_summary.csv` | one row per model × stage: mean, mean norm, per-channel standard deviation (mean, min, max), dead channels |
| `activation_stats_per_channel.csv` | one row per model × stage × channel: the channel's mean and standard deviation |


## The notebook

Run on Kaggle (GPU T4, Internet on, the CIFAR-10 dataset attached, the `HF_TOKEN` secret attached). Inference
only.

**Cell 1** writes `activations.py` (`%%writefile`): selecting the images, extracting the stages and computing
the statistics. Its `VERSION` is recorded in every JSON.

**Cell 2**, for each run 0, 1, 2:

1. clones the authors' code (pinned to `acd8e776a7a484488726378724f4b1b047837947`) and installs `nnsight`;
2. records a sha256 of `activations.py`, and this repository's commit when run inside a checkout of it
   (`null` on Kaggle);
3. reads CIFAR-10 from the attached dataset and selects the 10,000 test images in an order fixed by
   `IMAGE_SEED = 42`;
4. downloads the run's `model.pt` (final epoch) from Hugging Face and puts the model in evaluation mode;
5. computes the statistics in one pass over the images (batches of 500), checks the model's accuracy on the
   images against `robustness.json`'s clean accuracy, and writes `activation_stats.json`.

Statistics produced by `week2-c2.ipynb` at commit `2fa3c90` on Kaggle; each JSON records the sha256 of
`activations.py` (`fd337440063b…`), which matches cell 1 of that commit. Kaggle has no checkout of this
repository, so each JSON's `repo_commit` is `null`.


## Choices

| Choice | Reason |
| --- | --- |
| evaluation mode (`model.eval()`, asserted before extracting) | batch normalization uses its running statistics; batches then equal one image at a time |
| the 10,000 **test** images | the paper's Appendix B.6; the authors' code measures on reshuffled training images |
| rows ordered image by image, then position (h, w) | as in the authors' `measure_superposition` |
| statistics accumulated in float64 | the relu and layer1.1 stages have 10,240,000 rows each |
| `avgpool` left out | it has no spatial positions |

| Stage | Channels | Positions per image | Rows |
| --- | --- | --- | --- |
| relu | 64 | 32 × 32 | 10,240,000 |
| layer1.1 | 64 | 32 × 32 | 10,240,000 |
| layer2.1 | 128 | 16 × 16 | 2,560,000 |
| layer3.1 | 256 | 8 × 8 | 640,000 |
| layer4.1 | 512 | 4 × 4 | 160,000 |

## What each JSON holds

The model's Hugging Face path, run and training seed; the images (split, number, seed, fingerprint of the
order); the model's accuracy on them; the code (`activations_py` version, hash of `activations.py`, this
repository's commit, the authors' commit, PyTorch version); and per stage: channels, spatial size, rows, mean,
per-channel standard deviation (population, over all rows), per-channel mean, and the mean ℓ2 norm of a row.

## Reproducing the CSVs

```bash
uv run python scripts/set_b/week2_c2/c2_stats_export.py
```
