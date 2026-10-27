# Week 2: ε = 0 baseline models, activation statistics, and the count

Paper: *Superposition as Lossy Compression* (Bereska, Tzifa-Kratira, Samavi, Gavves; TMLR 2025),
[arXiv:2512.13568](https://arxiv.org/abs/2512.13568).
Code: [leonardbereska/superposition-measurement](https://github.com/leonardbereska/superposition-measurement)
(MIT license), pinned to commit `acd8e776a7a484488726378724f4b1b047837947` in every notebook.

## Setup

| Item | Value |
| --- | --- |
| Compute | Kaggle notebook, GPU T4, Internet on (measurement runs on free tiers only) |
| CIFAR-10 | private Kaggle dataset `ashleshaanil/cifar-10`, attached as input; `data_dir = /kaggle/input/datasets/ashleshaanil/cifar-10/data` |
| Storage | private Hugging Face repo `algoverse-iua/week2-c1-checkpoints` |
| Notebook pattern | cell 1 writes a module with `%%writefile activations.py`; cell 2 runs it |

## C2 · Activation extraction

**What:** for each C1 model (`model.pt`), activations at the five stages the authors' code reads for
ResNet-18 (`relu`, `layer1.1`, `layer2.1`, `layer3.1`, `layer4.1`; their sixth, `avgpool`, has no spatial
positions) on the 10,000 CIFAR-10 **test** images in an order fixed by seed 42, with spatial positions as rows.

| Stage | Channels | Positions per image | Rows |
| --- | --- | --- | --- |
| relu | 64 | 32 × 32 | 10,240,000 |
| layer1.1 | 64 | 32 × 32 | 10,240,000 |
| layer2.1 | 128 | 16 × 16 | 2,560,000 |
| layer3.1 | 256 | 8 × 8 | 640,000 |
| layer4.1 | 512 | 4 × 4 | 160,000 |

**Statistics per stage:** mean over all values, per-channel standard deviation (population, over all rows),
mean ℓ2 norm of a row; per-channel means are also stored. The activations themselves are recomputed when
needed and never saved.

**Files**

| File | Role |
| --- | --- |
| `week2_c2_extraction.ipynb` | the extraction notebook |
| `activation_stats_run{0,1,2}.json` | one record per model |

**Choices**

- The model is in evaluation mode (`model.eval()`), so batch normalization uses its running statistics;
  batches of 500 images then equal one image at a time.
- Rows are ordered image by image, then position (h, w), as in the authors' `measure_superposition`.
- Images: the test set, as the paper states (Appendix B.6). The authors' code measures on reshuffled
  training images instead.
- Each record stores the image seed and a fingerprint of the image order, and the model's accuracy on the
  10,000 images (equal to `robustness.json`'s clean accuracy).