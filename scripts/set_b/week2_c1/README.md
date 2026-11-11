# Week 2 C1: three ε = 0 models

Trains the three ε = 0 models of set (b) with Bereska et al.'s code: ResNet-18 (the authors' CIFAR-10
adaptation) on all ten CIFAR-10 classes, 200 epochs, batch 128, runs 0, 1 and 2 with training seeds 42, 43
and 44 (the authors' rule: 42 + run index), and the authors' defaults for everything else (SGD, learning rate
0.1, momentum 0.9, weight decay 5e-4, decay at epochs 100 and 150).

Paper: *Superposition as Lossy Compression* (Bereska, Tzifa-Kratira, Samavi, Gavves; TMLR 2025),
[arXiv:2512.13568](https://arxiv.org/abs/2512.13568).
Code: [leonardbereska/superposition-measurement](https://github.com/leonardbereska/superposition-measurement)
(MIT license), pinned to commit `acd8e776a7a484488726378724f4b1b047837947`.

## Files

| File | Description |
| --- | --- |
| `week2-c1.ipynb` | the training notebook (cells described below) |
| `ckpt_train.py` | a copy of the authors' `train_model` loop with a checkpoint every 10 epochs; cell 1 of the notebook writes this file |
| `run_0/`, `run_1/`, `run_2/`, `run_3/`, `run_4/` | each run's `history.json` (per-epoch losses, accuracies and seconds) and `robustness.json` (accuracy at test ε 0, 0.01, 0.02, 0.03): the record of the runs |
| `week2_c1_results.csv` | the accuracy table, built from those files by cell 3 |
| results_table.py | rebuilds the results table for runs 0–4 from Hugging Face, without a notebook |

## The notebook

Run on Kaggle (GPU T4, Internet on, the CIFAR-10 dataset attached, the `HF_TOKEN` secret attached), one model
per session.

**Cell 1** writes `ckpt_train.py` (`%%writefile`).

**Cell 2** trains one model, chosen by `RUN_IDX` (0, 1, 2, 3, 4):

1. clones the authors' code and checks out the pinned commit; installs `nnsight`;
2. finds the attached CIFAR-10 dataset and uses it as `data_dir` (no download);
3. builds the authors' CIFAR-10 configuration with all ten classes and batch size 128;
4. looks for the newest checkpoint of this run, locally or on Hugging Face; if `model.pt` is already on
   Hugging Face, the run is complete and the cell stops;
5. trains with `train_with_checkpoints` from `ckpt_train.py`, saving and uploading a checkpoint every
   10 epochs, then saves and uploads the final files.

`SMOKE_TEST = True` runs a two-epoch test instead: it trains one epoch, stops, deletes the local copy, resumes
from the checkpoint on Hugging Face and finishes the second epoch, under a separate `smoke_test/` folder.

**Cell 3** reads each run's `history.json` and `robustness.json` from Hugging Face and writes the accuracy
table (`week2_c1_results.csv` and a Markdown version).

## `ckpt_train.py`

The same model, optimizer, scheduler, loss, progressive ε, per-epoch validation and best-epoch rule as the
authors' `train_model`, with a checkpoint every 10 epochs. A checkpoint holds the model, optimizer and
scheduler states, the completed epoch, the best-so-far model with its epoch and score, the training history,
and the CPU and GPU random-number states, so a resumed run shuffles the data in the same order as an
uninterrupted one. Checkpoints are loaded onto the CPU, then moved to the GPU by `load_state_dict`.

Final files per run: `model.pt` (final epoch, in the authors' `save_model` format), `best_model.pt` (the epoch
with the best validation accuracy, with its epoch and score), `history.json`, `robustness.json`.

## Runs 3 and 4 (week 5 C0)

Two more ε = 0 models for the registered five-run result: runs 3 and 4, training seeds 45 and 46 (42 + run), trained
with the same notebook and settings as runs 0–2 (`RUN_IDX = 3`, then 4), on a Kaggle T4 (42.9 and 45.2 seconds per
epoch, close to runs 0–2's 43.3–46.6). Their checkpoints are on Hugging Face beside runs 0–2
(`week2_c1/cifar10_resnet18/batch128/eps_0.0/run_3/`, `run_4/`); their `history.json` and `robustness.json` are in
`run_3/` and `run_4/`.

| Run | Seed | Final val acc (epoch 200) | Best val acc (epoch) | Acc at ε 0.01 / 0.02 / 0.03 | s / epoch |
| --- | --- | --- | --- | --- | --- |
| 0 | 42 | 88.57% | 88.68% (epoch 146) | 1.29% / 0.03% / 0.00% | 43.3 |
| 1 | 43 | 88.93% | 89.05% (epoch 183) | 1.78% / 0.09% / 0.02% | 46.6 |
| 2 | 44 | 89.36% | 89.45% (epoch 190) | 2.02% / 0.13% / 0.01% | 44.4 |
| 3 | 45 | 88.96% | 89.04% (epoch 193) | 1.65% / 0.09% / 0.01% | 42.9 |
| 4 | 46 | 89.00% | 89.00% (epoch 200) | 1.82% / 0.16% / 0.07% | 45.2 |

Runs 3 and 4's final and best validation accuracies, and their accuracy under attack at ε = 0.01, fall inside runs
0–2's range. Three cells fall just outside it: run 4's accuracy under attack at ε = 0.02 (0.16% against 0.03–0.13%)
and at ε = 0.03 (0.07% against 0.00–0.02%), and run 3's 42.9 s per epoch (against 43.3–46.6). 
`results_table.py` rebuilds this table (and
`week2_c1_results.csv` / `.md`) from Hugging Face without a notebook; the notebook's cell 3 now loops over runs 0–4.