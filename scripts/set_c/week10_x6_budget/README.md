# X6 at 150 epochs

On the released CIFAR-100 checkpoint pair, NCL had higher normalized TopK error than CL for both reader seeds in both conditions. At k = 16, from epoch 50 to 150, both models’ errors fell by about 58–59%. The absolute gap more than halved, while the NCL/CL error ratio rose slightly in both conditions. Across the two conditions the absolute gap narrowed at all three k values. The ratio fell at k = 8 and rose at k = 16 and 32.

| Condition at k = 16 | Epoch | CL | NCL | NCL − CL | NCL / CL |
|---|---:|---:|---:|---:|---:|
| Standardized | 50 | 0.18554 | 0.28179 | +0.09625 | 1.519 |
| Standardized | 150 | 0.07644 | 0.11810 | +0.04166 | 1.545 |
| Globally rescaled | 50 | 0.18531 | 0.26710 | +0.08178 | 1.441 |
| Globally rescaled | 150 | 0.07582 | 0.11090 | +0.03508 | 1.463 |

Epoch 50 is the registered result. All 36 refits reproduced their original errors at that epoch. Epoch 150 is a diagnostic. CL and NCL are means over two reader seeds. Differences and ratios use those means before rounding.

The December 5 prediction was lower error for NCL. It remains unmet. The direction persisted when the optimizer budget rose from 100 to 300 steps. Loss was still falling over epochs 141–150. This one pair cannot establish convergence or identify a causal effect of class consistency.

## Evidence

The December 22 section (#118, merge 8398881) set the diagnostic after the original outcome was known. NCSA job 13396215 repeated all 36 fits from their original initializations. See [the individual trajectories and paired differences](PAIRED.md) for both seeds, late decline, dead fractions and the descriptive raw, k = 8 and k = 32 comparisons.

Run `python scripts/set_c/week10_x6_budget/replay.py` at repository root. The standard-library replay checks the archive digest, decision and original record pins, validates the trajectories in memory and compares the regenerated report and tables with the committed copies. It neither trains nor writes results. `records.tgz` holds the 36 JSON histories, summary and launch metadata. The launch list also names the original scheduler script and Git bundle, which are omitted. The decision, dated section, evidence and original training script are included unchanged.

The GPU runner expected the original private feature cache and pinned source in the directory layout in `diagnostic.py`, with the approved registration present on origin/main. The offline replay verifies recorded scores. It cannot reconstruct the underlying features. The diagnostic stops at 150 epochs.
