# Bereska et al. on Kaggle: testing-mode timing

Measures how long one training epoch of Bereska et al.'s CIFAR-10 pipeline takes on a free Kaggle T4, for
standard and adversarial (PGD) training at two batch sizes. The times feed the A100 request.

Paper: *Superposition as Lossy Compression: Measure with Sparse Autoencoders and Connect to Adversarial
Vulnerability* (Bereska, Tzifa-Kratira, Samavi, Gavves; TMLR 2025), [arXiv:2512.13568](https://arxiv.org/abs/2512.13568).
Code: [leonardbereska/superposition-measurement](https://github.com/leonardbereska/superposition-measurement) (MIT license).

## Files

| File | Description |
| --- | --- |
| `bereska.ipynb` | the original timing cell, as run on October 17, 2026 |
| `output_C2.png` | screenshot of that run's output: the record of the October 17 run |
| `timing.ipynb` | the timing cell with a pinned code version, the attached dataset and a CSV output as run on October 27, 2026 |
| `timing.csv` | the output of `timing.ipynb`: the record of its run on October 27, 2026 |


## Common to both notebooks

Each notebook has one code cell. Both use Kaggle with a T4 GPU and Internet on, and time the same thing:

- the authors' configuration with `testing_mode=True` (one epoch), `dataset_type="cifar10"` and all ten
  classes (the defaults are MNIST and classes 0 and 1);
- batch sizes 256 (the code's default) and 128 (the paper's);
- ε = 0 (standard training) and ε = 0.01 (PGD-10), with `torch.manual_seed(42)` before each run;
- one call to `train_model`, timed with `time.perf_counter()`: one training epoch plus the code's own
  validation pass at the end of the epoch.

`train_model` is called directly rather than through `run_training_phase`, because the latter also runs a PGD
robustness evaluation after each model, which would inflate the wall-clock time. Mixed precision is off: the
repository has no `autocast`, `GradScaler` or half-precision code.

## `bereska.ipynb` (October 17 2026)

The cell:

1. clones the authors' repository into `superposition-measurement/` at its then-current head (the version is
   not pinned or recorded);
2. installs `nnsight`;
3. prints the GPU name;
4. creates the data loaders with the authors' default data folder, so torchvision **downloads CIFAR-10**;
5. times the four runs and prints `batch …, eps …: … s per epoch` for each.

It writes no file. **Record: `output_C2.png`**, a screenshot of the October 17 run's output on a Kaggle
Tesla T4. It shows the CIFAR-10 download, which took 1:02:24 and happens before the timers start, followed by
the four times.

## `timing.ipynb` (October 27 2026)

The cell:

1. marks folders as safe for git (`safe.directory`), clones the authors' repository to
   `/kaggle/working/superposition-measurement` (re-cloning if an earlier clone is incomplete), and checks out
   commit `acd8e776a7a484488726378724f4b1b047837947`; if the checkout fails, it prints git's message and
   records the commit as `unknown`;
2. installs `nnsight`;
3. checks that the attached CIFAR-10 dataset is present and reads it from
   `/kaggle/input/datasets/ashleshaanil/cifar-10/data` (no download);
4. sets `n_epochs = 1` explicitly, in addition to testing mode;
5. times the four runs, prints each, and appends one row per run to `/kaggle/working/timing.csv`.

**Record: `timing.csv`**, the unedited output of the run on DATE_OF_TIMING_RUN.

| Column | Meaning |
| --- | --- |
| `date` | date of the run (Kaggle's clock, UTC) |
| `gpu` | GPU name |
| `torch` | PyTorch version |
| `bereska_commit` | short commit of the authors' code (`acd8e77`, or `unknown`) |
| `classes` | number of CIFAR-10 classes (10) |
| `batch_size` | 256 or 128 |
| `epsilon` | 0.0 or 0.01 |
| `training` | `standard` or `PGD-10` |
| `seconds_per_epoch` | wall-clock seconds for the one `train_model` call |


October 17 times are whole seconds, as printed. The two runs were separate Kaggle sessions; differences come
from the session (host, load, software image) and warm-up, not from the timed code, which is the same in
both. The A100 request uses October 17, 2026.

