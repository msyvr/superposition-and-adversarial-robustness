# Week 4 B4: set (c), its data, dataset class and six models

Set (c) separates feature dropping from scale without adversarial training. Its models are ResNet-18s with standard
training on Ilyas et al.'s constructed CIFAR-10 sets:

- **robust_CIFAR:** images that keep only the features a robust model uses;
- **non_robust_CIFAR:** images labelled by the non-robust features alone.

There are three seeds for each set, trained at the set (b) settings. Set (c) is fifth in the cut order, and is cut if
it does not fit in weeks 4 and 5.

## Data

The archive at https://andrewilyas.com/datasets.tar, as linked from github.com/MadryLab/constructed-datasets, was
downloaded on November 8, 2026: 2,459,299,840 bytes, SHA-256 `83fe38977eeaacb454ce1e94e7e5e79bd560e24d11fc8bfcdbfd5a859a7ad12f`.

Its `release_datasets/d_robust_CIFAR/` and `d_non_robust_CIFAR/` are kept unchanged. They are stored under the
README's names, `robust_CIFAR/` and `non_robust_CIFAR/`, in the private Kaggle dataset
[`edaraumamaheswar/iuha-set-c-data`](https://www.kaggle.com/datasets/edaraumamaheswar/iuha-set-c-data). The dataset
also holds `cifar-10-batches-py/`, the CIFAR-10 python release with torchvision's MD5s, for the real test set.

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `robust_CIFAR/CIFAR_ims` | 614,412,173 | `64d20d8bdfca55e074d0f592d900f42527a0ebbde91d730caad6c1aab298d9e5` |
| `robust_CIFAR/CIFAR_lab` | 410,330 | `5864e24be49310afda9345efc658dfcf6ba7ccd88afb77f5711dfc3fc2088d85` |
| `non_robust_CIFAR/CIFAR_ims` | 614,409,972 | `746f7c4b18d3567d40e6b2005a8d04724bce4e583239e926937a41fc2be67b20` |
| `non_robust_CIFAR/CIFAR_lab` | 408,458 | `96c42989e52b533dc49ebaadfeb02f9e5df30e8582f355f4488ead59de7232e5` |

Both sets load with the README's code (`torch.cat(torch.load(...))`):

| Set | Saved as | Images | Range | Per class |
| --- | --- | --- | --- | --- |
| robust_CIFAR | 100 tensors of 500 | 50,000 × 3 × 32 × 32, float32 | [0, 1], mean 0.484 | 5,000 each |
| non_robust_CIFAR | 84 tensors: 83 of 600, the last of 200 | 50,000 × 3 × 32 × 32, float32 | [0, 1], mean 0.474 | 5,000 each |

The dataset class's loader gives the same tensors as the README's code.

## Dataset class

`src/iuha/constructed.py`, tested in `tests/test_constructed.py` (15 tests, full coverage):

- `load_constructed` reads a set as the README does. It uses `weights_only=True`, so a downloaded file cannot run
  pickled code, and it checks the shape, the [0, 1] range, finiteness and the labels 0 to 9.
- `ConstructedCIFAR` has the attributes of Bereska et al.'s `CIFAR10Dataset` (all ten classes, 32 × 32, colour), and
  its `__getitem__` returns images untransformed. Their pipeline has no augmentation and no normalization.
- `set_c_loaders` builds their two loaders: the constructed set for training (shuffled, following the global seed) and
  the real CIFAR-10 test set for validation.

## Training

`train_set_c.py` trains one model with Bereska et al.'s code at `acd8e77` and the launch kit's `ckpt_train.py` (week 2
C5, v4). Both are unchanged, and the settings are set (b)'s ε = 0 models':

- ResNet-18 on all ten classes;
- 200 epochs at batch 128;
- SGD at 0.1, momentum 0.9, weight decay 5e-4, decay at epochs 100 and 150;
- training seed 42 + run;
- TF32 off.

The only difference is the training set. `ckpt_train`'s `create_dataloaders_from_config` is replaced by
`set_c_loaders`. The history's `val_acc` is then clean accuracy on the real CIFAR-10 test set after each epoch, and
`robustness.json` gives accuracy on that test set at the authors' test epsilons.

A checkpoint is written every 10 epochs and copied to
`algoverse-iua/week2-c1-checkpoints/set_c/cifar10_resnet18/batch128/<set>/run_<r>/`, and each run resumes from the
newest one there. `run_info.json` records:

- the set, run and seed;
- the device and torch version;
- the authors' and the repository's commits;
- the SHA-256 of the two training files.

**Tests before training** (Apple MPS, torch 2.14.1, `--smoke`; records in `smoke/`):

| Set | Run (seed) | Learning rate | Epochs | Final train loss | Real test accuracy | At ε = 0.01 to 0.03 |
| --- | --- | --- | --- | --- | --- | --- |
| robust_CIFAR | 0 (42) | 0.1 | 1 | 2.053 | 21.90% | 11.9, 5.5, 2.5% |
| non_robust_CIFAR | 1 (43) | 0.1 | 1 | 2.375 | 10.01% | about 10% |
| non_robust_CIFAR | 0 (42) | 0.1 | 15 | 0.701 | 46.25% | 0% |
| non_robust_CIFAR | 0 (42) | 0.01 | 5 | 1.049 | 25.65% | 0% |

The one-epoch tests are the dataset class's test: both sets pass through the authors' training loop, and the log
names the training set (50,000 images) and the real test set (10,000).

**In the smoke test, non_robust_CIFAR started late at the registered learning rate.** At 0.1 on MPS, the training loss
sat at ln 10 (2.304, the uniform prediction) for epochs 2 to 8, fell from epoch 9, and reached 0.70 at epoch 15, with
real-test accuracy at 46%. At 0.01 it learned from the first epoch. robust_CIFAR learned from the first epoch at 0.1.

A delay of about eight epochs in 200 left the registered settings usable, so set (c) trained at them unchanged. Each
non_robust_CIFAR run's log was checked once it passed epoch 30, and a run still at chance then would have been posted
before anything else was done. Ilyas et al. trained this set at 0.1 with data augmentation, on a ResNet-50 (their
Table 3); Bereska et al.'s pipeline has no augmentation.

**The full runs did not start late.** On the Kaggle T4s, non_robust_CIFAR's training loss left ln 10 at epoch 3 for
seed 42 (2.305 at epoch 2, 2.238 at epoch 3) and at epoch 2 for seeds 43 and 44 (2.230 and 2.192), in
`runs/non_robust_CIFAR/run_*/history.json`. The late start was in the MPS smoke test only, so the methods need no
sentence about it.

**Fallback (fixed November 9, 2026, at Monica's request):** if any non_robust_CIFAR seed is still at chance at epoch 30,
both sets retrain at learning rate 0.01, under a dated section of docs/prereg.md, since changing one set alone would mix
the learning rate into the comparison. This was written after seeds 0 and 1 had passed epoch 30 above chance (70.1% and
48.3% real-test accuracy) and before seed 2 started.

`--smoke-lr` exists only for this diagnosis and is refused without `--smoke`.

## On Kaggle

The repository is private, so `build_kernel.py` writes a self-contained kernel to `kernel/`. It embeds `ckpt_train.py`,
`constructed.py` and `train_set_c.py` byte for byte, with their SHA-256 and the commit they came from.

On GPU T4 x2, each set's three seeds run in turn on their own GPU. A run took 3.1 hours on robust_CIFAR and 3.55 on
non_robust_CIFAR, so the six took about 11 of Kaggle's 12 hours. Running the kernel again resumes unfinished runs and
skips finished ones. It needs the `HF_TOKEN` secret attached (Add-ons > Secrets). That token must be able to write to
the repository, which needs the "write" role in `algoverse-iua`: a contributor can write only to repositories they
created. The CLI pushes the code; a run started from the CLI could not read the secret, so start it from the Kaggle
editor (Save Version > Save & Run All):

```bash
uv run python scripts/set_c/week4_b4/build_kernel.py
uvx --with six kaggle kernels push -p scripts/set_c/week4_b4/kernel --no-run
```

## Results

The six models trained in kernel version 7, from November 9 at 16:07 EST to November 10 at 03:12. `collect_runs.py`
reads each run's `run_info.json`, `history.json` and `robustness.json` from the repository at a pinned revision
(`e8b7fc6`), copies them to `runs/`, and writes `runs_summary.md` and `runs_summary.json`. Every run matches the
registered settings, commit `29dfad6` and the training files' SHA-256.

Clean accuracy on the real CIFAR-10 test set, for the model after epoch 200 (`model.pt`, the one set (c) is measured
on):

| Set | Seed 42 | Seed 43 | Seed 44 | Mean ± SD |
| --- | --- | --- | --- | --- |
| robust_CIFAR | 79.21% | 79.60% | 79.69% | 79.50% ± 0.26 |
| non_robust_CIFAR | 82.70% | 83.19% | 82.74% | 82.88% ± 0.27 |

Every non_robust_CIFAR seed had left chance by epoch 30 (70.1%, 48.3% and 60.5%), so the fallback above did not apply.
Under the authors' attack at ε = 0.01, the robust_CIFAR models keep 19 to 21% and the non_robust_CIFAR models 0%, the
direction Ilyas et al. report. Each `model.pt`'s SHA-256 is in `runs_summary.md`.

```bash
HF_TOKEN=... uv run --with huggingface_hub python scripts/set_c/week4_b4/collect_runs.py
```
