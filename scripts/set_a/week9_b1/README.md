# Week 9 B1: second check of the comparisons' outcomes

Week 9's B1 asks for a second check of the comparisons, as in week 5 B2: each outcome recomputed from the committed
files. The comparisons are Ashlesha's (week 7 Z3, #96): the eight sign calls between model series, under the rule
registered on December 5, 2026 (`docs/prereg.md`, week 6 A3). The known-geometry half of B1 is in
`scripts/exact/week9_b1/`.

## Result

All 293 checks pass. The eight calls are confirmed: none opposite, two matching and six unresolved. The largest
numerical difference from a committed value is 1.4e-17. The table of calls with their intervals is in
`b1_comparisons_recheck.md`, and every check is in `b1_comparisons_recheck.json`.

| What is checked | Checks |
| --- | --- |
| Each model's value, from the deepest committed source | 108 |
| Each response's slope and 95 percent interval (P, G and P − G) | 54 |
| The norm ratio | 6 |
| The within-series outcome, and the share beside "remains" | 12 |
| `sign_calls.json` itself: its input hashes, series order and 16 intervals | 59 |
| Each series' sign in each call | 16 |
| The eight calls | 8 |
| Their tally, against the one `sign_calls.md` prints | 1 |
| The ℓ∞ series' late-decline check | 29 |

- **The capacity comparison is unresolved in all four calls.** ResNet-50's rescaled count is the only supported sign
  among the ℓ2 counts, and ResNet-18's TopK error falls where ResNet-50's is unresolved.
- **The two matching calls are the perturbation-model comparison's TopK error**, standardized and rescaled: the
  ResNet-18 error falls with ε under both ℓ2 and ℓ∞ training.
- **The ℓ∞ series needs no refit.** Its highest-ε fits decline more than its ε = 0 fits, by 5.3 (standardized) and
  14.1 (rescaled) times the seed spread. That would move the slopes down, and both intervals already lie below zero.

## Method

- **Own arithmetic.** The script does not import `decision.py` or `sign_calls.py`. The slope and its standard error
  come from the sums of squares. The 97.5 percent point of t on two degrees of freedom comes from that distribution's
  closed-form CDF, so no statistics library is used. The tests compare both with `decision.py`.
- **Inputs, read with `git show` at pinned merge commits** (nothing downloaded or refitted): #54 (`6f11488`) for the
  ResNet-50 ℓ2 series, #78 (`727144b`) for the ResNet-18 ℓ2 series, and #96 (`39f96fc`) for the ResNet-18 ℓ∞ series,
  `sign_calls.json` and `linf_late_decline.json`. Each file's SHA-256 is in the JSON.
- **Model values.** ResNet-50's are the means of the two seeds in its per-seed file. ResNet-18 ℓ2's are read from its
  per-model records. ResNet-18 ℓ∞'s are compared with its CSV.
- **Tolerance.** 1e-12 plus 1e-9 times the committed value.
- **Missing inputs stop the run.** A series without all 36 model values, a late-decline record without both
  conditions, all four ε and two seeds each, or a calls file without eight calls raises an error instead of passing
  with fewer checks.

## Not checked

- The ResNet-18 ℓ∞ series has no committed per-seed file, so its model values are checked against its CSV only.
- No per-epoch loss is committed for the ℓ∞ fits, so the late-decline check starts from the recorded declines.
- No checkpoint is loaded and no autoencoder is refitted: each model's value is taken as committed.
- The numbers as printed in the paper are not read here. #108 replays those.

## Reproduce

From the repository root, with no GPU or token:

```sh
uv run python scripts/set_a/week9_b1/b1_comparisons_recheck.py
uv run pytest tests/test_b1_comparisons_recheck.py -q
```

The script rewrites `b1_comparisons_recheck.json` and `.md` and exits 1 if any check fails. The test that compares
a rerun with the committed report allows the recomputed floats to differ in their last digits between platforms.
