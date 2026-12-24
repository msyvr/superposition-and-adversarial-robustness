# Week 9 B1: second check of the known-geometry numbers

Week 9's B1 asks for a second check of the known-geometry numbers, each recomputed from the committed files. These are
Indranil's constructed cases: week 2 A1 (#9), a perturbed pentagon and a trained toy code, each shrunk, rotated to
lower overlap at fixed norms, and with a feature dropped; and week 3 A1 (#47), figure 1, which adds the effective
count and the TopK error on the same codes. The comparisons' half of B1 is in `scripts/set_a/week9_b1/`.

## Result

All 251 checks pass. Every committed number in the two tables and in figure 1 is reproduced. The per-group counts and
largest differences are in `b1_known_geometry_recheck.md`, and every check is in `b1_known_geometry_recheck.json`.

| What is checked | Checks | Largest difference |
| --- | --- | --- |
| Pentagon: the code, its weight readouts and per-feature values | 46 | 1.8e-15 |
| Pentagon: exact risk at four noise levels, and the mean code norm | 17 | 2.2e-16 |
| Trained toy: weight readouts and per-feature values | 47 | 1.1e-9 |
| Trained toy: the mean code norm that sets the noise, by an independent estimate | 1 | 0.0004 (0.2 combined standard errors) |
| Trained toy: risks on the registered draws | 12 | 0 |
| Trained toy: risks with another seed | 12 | 0.035 (2.0 combined standard errors) |
| The shrunk rows' risks against the base rows one noise level up | 6 | 0 |
| Figure 1: exact rows, both codes | 54 | 1.7e-16 |
| Figure 1: fitted rows, from the 80 fit records | 48 | 1.4e-14 |
| The README's statements about the fits | 8 | 0 |

- **The pentagon is rebuilt from the registered settings alone**: the seed's five angle offsets, the regular pentagon
  for the rotation, and concept 1 for the drop. Its risk is summed over the 32 presence states with this script's own
  formula.
- **The trained toy's readouts come from the checkpoint itself**, `s29_r01.npz`, whose SHA-256 equals the registered
  one. The dropped concept is 83, as committed.
- **The rotated toy code is checked without its weights.** The committed summary records that the rotation reached
  the frame-potential lower bound E²/m. A code at that bound has W Wᵀ = (E/m) I, which fixes its squared-dot
  interference and each feature's M from the column norms alone. Those values equal the committed ones, to 1e-9 for
  the per-feature M.
- **The toy's risks reproduce digit for digit on the registered draws.** With another seed they are 0.02 to 0.04
  lower, 1.0 to 2.0 combined standard errors; the shrunk code at the largest noise is 0.002 lower (0.1). The twelve
  comparisons share one set of draws, so that is close to one comparison. Six more seeds, tried while writing this
  and not in the report, gave base risks at the smallest noise from 10.134 to 10.191, around the committed 10.173.
- **Figure 1's fitted rows are the fit records' means and same-seed differences.** The README's statements also hold:
  four firing atoms in every pentagon base and shrunk count fit and 40 in the toy's, and 34 of the 40 TopK fits with a
  loss that fell from epoch 41 to 50.

## Method

- **Own code.** The script imports nothing from `scripts/exact/week2_a1` or `week3_a1`. The readouts come from the
  Gram matrix by a different route from the producer's (the squared Gram sum less the squared norms).
- **Inputs, read with `git show` at #47's merge** (`39fa9d3`): the two tables, the two per-feature files and
  `summary.json` from week 2 A1, and `figure1.csv` and `fit_records.json` from week 3 A1. Each file's SHA-256 is in the
  JSON. The settings are `[exact.week2_a1]` in `config.toml`.
- **The checkpoint** is not in the repository. It is the standard arm's S = 0.9, restart 1 model in the private Kaggle
  dataset `edaraumamaheswar/iuha-toy-checkpoints`. Without `--checkpoint` the script checks everything except the
  trained toy's readouts and risks.
- **Tolerance.** 1e-12 plus 1e-9 times the committed value; 1e-8 for the rotated toy code's per-feature M, which
  comes from a numerical optimum; and 5 combined standard errors for the second Monte Carlo run and for the mean
  code norm. A NaN in a committed file fails its check.

## Not checked

- The rotated toy code's risk row, since its weights are not committed.
- The toy's noise levels use the registered base mean code norm, 1.68284, which week 2 B1 measured on 102,400 inputs.
  It is checked by an estimate on other inputs (1.68245 ± 0.0013), not recomputed from B1's.
- The 80 autoencoder fits are not refitted.
- The exact radii of week 1 A1, which the weight measures and figure 1 do not use.
- The numbers as printed in the paper's known-geometry section.

## Reproduce

From the repository root, with no GPU or token:

```sh
uv run python scripts/exact/week9_b1/b1_known_geometry_recheck.py --checkpoint <folder>/s29_r01.npz
IUHA_TOY_CHECKPOINT=<folder>/s29_r01.npz uv run pytest tests/test_b1_known_geometry_recheck.py -q
```

The script rewrites `b1_known_geometry_recheck.json` and `.md` and exits 1 if any check fails. A run without
`--checkpoint` is partial (152 checks), so it writes nothing unless `--out <folder>` is given, and the committed
report stays the complete one. Without `IUHA_TOY_CHECKPOINT`, the one test that needs the checkpoint is skipped.

The tests compare a rerun with the committed report exactly, except for the recomputed floats, which may differ in
their last digits between platforms (within 1e-12 plus 1e-9 times the value).
