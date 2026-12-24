# X6 at 150 epochs

NCL retained higher normalized TopK error at 150 epochs on the released CIFAR-100 pair. The absolute difference shrank by more than half. Both seeds agreed under each target condition.

| k = 16, NCL minus CL | Registered 50 | Repeat 50 | Diagnostic 150 |
|---|---:|---:|---:|
| Standardized | +0.09625 | +0.09625 | +0.04166 |
| Globally rescaled | +0.08178 | +0.08178 | +0.03508 |

The December 5 prediction was lower error for NCL. It remains unmet. The direction persisted when the optimizer budget rose from 100 to 300 steps. Loss was still falling over epochs 141–150. This one pair cannot establish convergence or identify a causal effect of class consistency.

## Evidence

The December 22 section (#118, merge 8398881) set the diagnostic after the original outcome was known. NCSA job 13396215 repeated all 36 fits from their original initializations. All 36 errors at epoch 50 matched #116 exactly. See [the individual trajectories and paired differences](PAIRED.md) for both seeds, late decline, dead fractions and the descriptive raw, k = 8 and k = 32 comparisons.

Run `python scripts/set_c/week10_x6_budget/replay.py` at repository root. The standard-library replay checks the archive digest, decision and original record pins, validates the trajectories in memory and compares the regenerated report and tables with the committed copies. It neither trains nor writes results. `records.tgz` holds the 36 JSON histories, summary and launch metadata. The launch list also names the original scheduler script and Git bundle, which are omitted. The decision, dated section, evidence and original training script are included unchanged.

The GPU runner expected the original private feature cache and pinned source in the directory layout in `diagnostic.py`, with the approved registration present on origin/main. The offline replay verifies recorded scores. It cannot reconstruct the underlying features. The diagnostic stops at 150 epochs.
