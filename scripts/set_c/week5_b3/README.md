# Week 5 B3 and B4: set (c) measured, and its robustness readouts

Set (c)'s six models (week 4 B4, #62) are ResNet-18s trained with standard training on Ilyas et al.'s `robust_CIFAR`
and `non_robust_CIFAR`, three seeds each. This directory measures them as set (b) was measured.

- **B3, the measures** (`set_c_measure.py`): week 4 C1's measurement at layer4.1, run by C1's own code
  (`scripts/set_b/week4_c1/c1_measure.py`, imported). Per model: the activation statistics, the count and the
  comparison statistic (raw, global rescale, standardize), and the TopK error (standardize and global rescale; k = 8,
  16, 32).
- **B4, the readouts** (`set_c_readouts.py`): PGD-20 accuracy at ℓ∞ ε = 0.03, as week 4 C2's manipulation check, and
  accuracy under Gaussian noise at σ in {0.05, 0.1, 0.2, 0.4} times the mean input norm, as week 5 C1.

## What set (c) changes

Each is recorded in `docs/prereg.md`, "November 10, 2026: decision.py's set (c) comparison merged", before any set (c)
activation was extracted.

- **The global rescale's reference is the mean clean norm of all six models** (the week plan's B3).
- **The clean tensor fills the adversarial slot** of the count and the comparison statistic, with autoencoder seeds
  1003 and 1004. The models had no training attack, so they are entered at ε = 0, and `c1_measure` treats them as it
  treats set (b)'s ε = 0 models.
- **One platform for all six:** a Kaggle T4, TF32 off. Every result file records the GPU and the torch version, and
  the report refuses results from more than one platform.

Each `model.pt` is checked against the SHA-256 that week 4 B4 recorded (`../week4_b4/runs_summary.json`) before
anything is measured on it.

## Files

| File | What it is |
| --- | --- |
| `set_c_measure.py` | B3: the norms and reference (`--norms`), the measures (`--groups`), the report (`--report`) |
| `set_c_readouts.py` | B4: PGD-20 and noise accuracy, and their report (`--report`) |
| `set_c_outcomes.py` | B3's comparison: `decision.set_c_outcome` and the per-measure, per-condition Welch intervals, from the committed values |
| `build_kernel.py` | builds the Kaggle kernel that runs both, carrying the repository's files byte for byte |
| `kernel/` | the built kernel and its metadata (`edaraumamaheswar/iuha-set-c-measures`) |

Results are on Hugging Face (`algoverse-iua/week2-c1-checkpoints`) under `set_c/week5_b3/`: `norms/`,
`reference.json`, `measures/<group>/run_<r>/layer4.1/` and `readouts/<group>/run_<r>.json`. The reports
(`set_c_values.csv` and `.md`, `set_c_rescale.json`, `set_c_readouts.json`, `.csv` and `.md`) are committed here once
the six models are measured.

## Running it

```bash
uv run python scripts/set_c/week5_b3/build_kernel.py
uvx --with six kaggle kernels push -p scripts/set_c/week5_b3/kernel
```

Then, in the Kaggle editor: attach the `HF_TOKEN` secret, choose GPU T4 x2, and Save & Run All. The kernel runs the
norms pass, the readouts, then one set per GPU, and writes both reports to `/kaggle/working/out`. Results are uploaded
as they finish, so a second run continues where the first stopped.

Tests: `tests/test_set_c_measure.py` (23).
