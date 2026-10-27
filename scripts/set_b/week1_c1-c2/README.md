# Bereska et al. on Kaggle: testing-mode timing (`Bereska.ipynb`)

Measures how long one training epoch of Bereska et al.'s CIFAR-10 pipeline takes on a free Kaggle T4,
for standard and adversarial (PGD) training, at two batch sizes. The result, `timing.csv`, is the timing
file the A100 request uses to estimate GPU hours.

Paper: *Superposition as Lossy Compression: Measure with Sparse Autoencoders and Connect to
Adversarial Vulnerability* (Bereska, Tzifa-Kratira, Samavi, Gavves; TMLR 2025),
[arXiv:2512.13568](https://arxiv.org/abs/2512.13568).
Code: [leonardbereska/superposition-measurement](https://github.com/leonardbereska/superposition-measurement)
(MIT license), pinned to commit `acd8e77` (`acd8e776a7a484488726378724f4b1b047837947`), the version
used for the week-2 training runs.

## What is measured

| Setting | Values |
| --- | --- |
| Model | ResNet-18 adapted to CIFAR-10 (the authors' default) |
| Data | CIFAR-10, all ten classes (the code's default is MNIST with classes 0 and 1, so both are overridden) |
| Batch size | 256 (the code's default) and 128 (the paper's) |
| Training | ε = 0 (standard) and ε = 0.01 (PGD, 10 steps, step size 2/255) |
| Epochs | one per run (`testing_mode=True`) |
| Timed | one call to `train_model`, i.e. one training epoch plus the code's own validation pass at the end of the epoch |

`train_model` is called directly rather than through `run_training_phase`, because the latter also
runs a PGD robustness evaluation after each model, which would inflate the wall-clock time. The code
logs no times, so the notebook times each call with `time.perf_counter()`.

## Setup on Kaggle

1. Create a notebook. In **Session options**: Accelerator **GPU T4**, **Internet on**
   (needs a phone-verified Kaggle account).
2. **Add Input**: the team's private CIFAR-10 dataset (`ashleshaanil/cifar-10`). It is mounted at
   `/kaggle/input/datasets/ashleshaanil/cifar-10/data`, which contains `cifar-10-batches-py/`.
   Attaching it avoids the one-hour download from the CIFAR-10 server.
3. Run the timing cell on its own (Shift+Enter), not *Run All*, so no older cell runs with it.

The cell:

- clones the authors' code to `/kaggle/working/superposition-measurement` and checks out the pinned commit;
- installs `nnsight`, the one package the code needs that Kaggle lacks;
- for each batch size, builds the config with `testing_mode=True`, all ten classes and
  `data_dir` pointing at the attached dataset;
- times one `train_model` call at ε = 0 and at ε = 0.01, with `torch.manual_seed(42)` before each;
- appends one row per run to `timing.csv`.

## Output: `timing.csv`

One row per run, appended (rerunning adds rows; delete the file first for a clean one).

| Column | Meaning |
| --- | --- |
| `date` | date of the run |
| `gpu` | GPU name, e.g. `Tesla T4` |
| `torch` | PyTorch version |
| `bereska_commit` | short commit of the authors' code (`acd8e77`) |
| `classes` | number of CIFAR-10 classes (10) |
| `batch_size` | 256 or 128 |
| `epsilon` | 0.0 or 0.01 |
| `training` | `standard` or `PGD-10` |
| `seconds_per_epoch` | wall-clock seconds for the one `train_model` call |

Mixed precision: **off**. The repository has no `autocast`, `GradScaler` or half-precision code, so
training runs in full 32-bit precision.

## Results

Fill in from `timing.csv`.

| Batch size | ε = 0, standard (s/epoch) | ε = 0.01, PGD-10 (s/epoch) |
| --- | --- | --- |
| 256 | 41 | 590 |
| 128 | 47 | 600 |

GPU: ___T4 Tesla___ · PyTorch: ___2.11.0+cu128___ · Mixed precision: off


## Reading the numbers

- **The ε = 0.01 time includes an adversarial check every epoch.** Inside `train_model`, when ε > 0,
  each epoch also runs a PGD-10 attack over the 10,000 validation images. The real 200-epoch runs pay
  this too, so the time is the right one for the A100 estimate.
- **One epoch trains at a third of the target ε.** The code ramps ε up (a third of the target in the
  first 20% of epochs), so a one-epoch run trains at about ε = 0.0033. PGD still takes all 10 steps,
  so the time per epoch is unaffected.
- **The first run includes warm-up** (CUDA start-up, cuDNN algorithm selection), so batch 256, ε = 0
  may read slightly high.
- **Expected run time of the cell:** about 20–25 minutes, mostly the two ε = 0.01 runs (about 8–10
  minutes each); the ε = 0 runs take under a minute each.

Estimating the full grid from the table: seconds per epoch × 200 epochs × number of models, per GPU.

