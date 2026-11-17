# Week 5 B3 and B4: set (c) measured, and its robustness readouts

Set (c)'s six models (week 4 B4, #62) are ResNet-18s trained with standard training on Ilyas et al.'s `robust_CIFAR`
and `non_robust_CIFAR`, three seeds each. This directory measures them as set (b) was measured.

- **B3, the measures** (`set_c_measure.py`): week 4 C1's measurement at layer4.1, run by C1's own code
  (`scripts/set_b/week4_c1/c1_measure.py`, imported). Per model: the activation statistics, the count and the
  comparison statistic (raw, global rescale, standardize), and the TopK error (standardize and global rescale; k = 8,
  16, 32).
- **B4, the readouts** (`set_c_readouts.py`): PGD-20 accuracy at ℓ∞ ε = 0.03, as week 4 C2's manipulation check, and
  accuracy under Gaussian noise at σ in {0.05, 0.1, 0.2, 0.4} times the mean input norm, as week 5 C1.

## Result (November 14)

All six models were measured in one Kaggle run on a Tesla T4 (torch 2.11.0+cu130, TF32 off), kernel code from
`e452d97`. Every `model.pt` matched week 4 B4's SHA-256, and each model's clean accuracy equals its training record.

**The decision rule** (`set_c_outcomes.md`; each value over the non-robust group's mean, robust minus non-robust,
Welch 95 percent intervals across the three seeds per group):

| Measure | P | G | R_P | R_G | Δ | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| Count | raw | rescale | +1.516 [+1.146, +1.886] | +1.734 [+1.342, +2.126] | −0.218 [−0.274, −0.162] | none (no published sign on set (c)) |
| TopK error, k = 16 | standardize | rescale | +2.169 [+1.545, +2.794] | +1.793 [+1.555, +2.032] | +0.376 [−0.014, +0.766] | not reproduced |

- **The TopK error is higher, not lower, for the robust-data models:** 0.0261 against 0.0082 standardized, about 3.2
  times. The published sign maps to lower, so the outcome is "not reproduced". It is also higher at k = 8 and 32 and
  under the rescale.
- **The count is about 2.5 times higher for the robust-data models** (63.1 against 25.1 raw), and the rescale widens
  the gap, since Δ is below zero. The count has no outcome on set (c).
- **The norm ratio is 0.822:** the robust-data models' mean activation norm (4.71) is below the non-robust models'
  (5.74). In set (b) the more robust models had the larger norm (ratio 1.27 at five runs). The count's
  adversarial-input ratio equals the clean one, because the clean tensor fills that slot.
- **The comparison statistic is 3.0 times higher** for the robust-data models (207.0 against 69.0), in every condition.

**Robustness readouts** (`set_c_readouts.md`; top-1 accuracy in percent, mean over three seeds, SD in brackets):

| Training data | Clean | PGD-20, ℓ∞ 0.03 | σ 0.05 | σ 0.1 | σ 0.2 | σ 0.4 |
| --- | --- | --- | --- | --- | --- | --- |
| robust_CIFAR | 79.50 (0.26) | 0.15 (0.02) | 78.51 (0.48) | 73.90 (0.89) | 53.85 (2.37) | 25.87 (1.69) |
| non_robust_CIFAR | 82.88 (0.27) | 0.00 (0.00) | 75.26 (0.54) | 41.63 (1.68) | 17.09 (0.91) | 12.44 (0.16) |

- **Neither group withstands PGD-20 at 0.03.** The robust-data models keep 0.15 percent. They are the more robust
  group only at smaller radii (19 to 21 percent at the authors' ε = 0.01, week 4 B4) and under noise.
- **Under Gaussian noise the robust-data models are far more accurate:** 53.9 against 17.1 percent at σ 0.2.

`set_c_comparison.png` (B5's figure) draws every model's value over the non-robust mean, per measure and condition.

**The TopK fits' convergence** (`set_c_late_decline.md`, week 4 B2's comparison between the two groups):

- **Limitation: at k = 16 the non-robust models' fits are unstable, not merely unconverged.** At epoch 50, 1,299 to
  1,919 of 4,096 latents are dead in their six standardized fits and 114 to 2,303 in their six rescaled fits. The
  robust-data models' fits have 4 to 12 and 3 to 7. Five of the six standardized non-robust fits have a loss rise of
  more than 5 percent between two epochs in epochs 41 to 50, and three of the twelve non-robust fits end above their
  epoch-41 loss. So the late decline's seed spread is large (0.118 and 0.085), and the groups' difference over it
  (0.3 and 0.0) says little.
- **The outcome does not depend on it, and no refit is needed** (Monica's review of #75, November 16). The outcome
  reads the registered epoch-50 error. The instability can only make the non-robust error too high, so a converged
  fit would lower it and move R_P further from the published sign. For the sign to flip, the non-robust error would
  have to rise about 3.2 times. The two groups' errors do not overlap: 0.0074 to 0.0100 for the non-robust fits,
  0.0214 to 0.0276 for the robust-data fits. This is an inference, not a measurement: no longer fit was run.
- **At k = 32 both groups' fits are stable** (at most 47 dead latents, no loss rise), and the robust-data models'
  error is still about 2.8 times higher (0.0131 against 0.0047 standardized).
- Δ's interval at k = 16 ([−0.014, +0.766]) is wide for the same reason. The outcome does not depend on it, since
  R_P is on the side opposite the published sign.

Indranil's A4 is the second check of these numbers.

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
| `set_c_figure.py`, `set_c_comparison.png` | B5's figure, from the committed values |
| `set_c_values.csv`, `.md`, `set_c_rescale.json` | B3: every model's values, norms, hash and platform |
| `set_c_outcomes.json`, `.md` | B3: the decision rule's result and the per-condition table |
| `set_c_readouts.json`, `.csv`, `.md` | B4: the six models' readouts |
| `set_c_late_decline.py`, `.json`, `.md` | the TopK fits' late decline and stability by group (needs `HF_TOKEN`) |
| `logs/` | the Kaggle run's logs |
| `build_kernel.py` | builds the Kaggle kernel that runs both, carrying the repository's files byte for byte |
| `kernel/` | the built kernel and its metadata (`edaraumamaheswar/iuha-set-c-measures`) |

Results are on Hugging Face (`algoverse-iua/week2-c1-checkpoints`) under `set_c/week5_b3/`: `norms/`,
`reference.json`, `measures/<group>/run_<r>/layer4.1/` and `readouts/<group>/run_<r>.json`. The reports here were written by the kernel from those files.

## Running it

```bash
uv run python scripts/set_c/week5_b3/build_kernel.py
uvx --with six kaggle kernels push -p scripts/set_c/week5_b3/kernel
```

Then, in the Kaggle editor: attach the `HF_TOKEN` secret, choose GPU T4 x2, and Save & Run All. The kernel runs the
norms pass, the readouts, then one set per GPU, and writes both reports to `/kaggle/working/out`. Results are uploaded
as they finish, so a second run continues where the first stopped.

Tests: `tests/test_set_c_measure.py` (28).
