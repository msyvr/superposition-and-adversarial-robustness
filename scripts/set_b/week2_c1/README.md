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
| `run_0/`, `run_1/`, `run_2/` | each run's `history.json` (per-epoch losses, accuracies and seconds) and `robustness.json` (accuracy at test ε 0, 0.01, 0.02, 0.03): the record of the runs |
| `week2_c1_results.csv` | the accuracy table, built from those files by cell 3 |

## The notebook

Run on Kaggle (GPU T4, Internet on, the CIFAR-10 dataset attached, the `HF_TOKEN` secret attached), one model
per session.

**Cell 1** writes `ckpt_train.py` (`%%writefile`).

**Cell 2** trains one model, chosen by `RUN_IDX` (0, 1 or 2):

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

