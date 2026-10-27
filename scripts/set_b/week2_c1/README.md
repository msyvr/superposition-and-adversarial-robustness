# Week 2: ε = 0 baseline models, activation statistics, and the count

Paper: *Superposition as Lossy Compression* (Bereska, Tzifa-Kratira, Samavi, Gavves; TMLR 2025),
[arXiv:2512.13568](https://arxiv.org/abs/2512.13568).
Code: [leonardbereska/superposition-measurement](https://github.com/leonardbereska/superposition-measurement)
(MIT license), pinned to commit `acd8e776a7a484488726378724f4b1b047837947` in every notebook.

## Shared setup

| Item | Value |
| --- | --- |
| Compute | Kaggle notebook, GPU T4, Internet on (measurement runs on free tiers only) |
| CIFAR-10 | private Kaggle dataset `ashleshaanil/cifar-10`, attached as input; `data_dir = /kaggle/input/datasets/ashleshaanil/cifar-10/data` |
| Storage | private Hugging Face repo `algoverse-iua/week2-c1-checkpoints` |
| Notebook pattern | cell 1 writes a module with `%%writefile ckpt.py`; cell 2 runs it |

## C1 · Three ε = 0 models

Week 2-C1 trains the three ε = 0 models of set (b) with Bereska et al.'s code.

**What:** ResNet-18 (the authors' CIFAR-10 adaptation) on all ten classes, 200 epochs, batch 128,
ε = 0, runs 0, 1, 2 with training seeds 42, 43, 44 (the authors' rule: 42 + run index); the authors'
defaults for everything else (SGD, lr 0.1, momentum 0.9, weight decay 5e-4, decay at epochs 100 and 150).

**Files**

| File | Role |
| --- | --- |
| `week2_c1_training.ipynb` | the training notebook |
| `week2_c1_results.csv` | the accuracy table |

**Checkpoints** hold the model, optimizer, scheduler, completed epoch, best-so-far model with its epoch and
score, training history, and random-number states, so a resumed run continues as an uninterrupted one would
(same data order). One model per Kaggle session; a rerun resumes from the newest checkpoint on Hugging Face
and skips a finished run.

**Outputs** on Hugging Face, `week2_c1/cifar10_resnet18/batch128/eps_0.0/run_N/`:
`model.pt` (final epoch, the authors' format), `best_model.pt` (best validation epoch), `history.json`,
`robustness.json` (accuracy at test ε 0, 0.01, 0.02, 0.03, as the authors' training phase records),
`ckpt_epoch010.pt` … `ckpt_epoch200.pt`.

**Notes**

- With the authors' CIFAR-10 defaults, early stopping is off, so their code saves the **final** epoch.
  Their best-epoch tracking keeps a shallow copy (`state_dict().copy()`) that follows the live weights.
  `ckpt_train.py` keeps a real copy, and both `model.pt` and `best_model.pt` are saved.
- Their validation set is the CIFAR-10 test set, so the "best" epoch is chosen on test data.
- The test-ε columns are attacks on these normally trained models, not adversarial training.
- Measured on a T4: about 46 s per epoch at batch 128, so about 2.5 hours per model.