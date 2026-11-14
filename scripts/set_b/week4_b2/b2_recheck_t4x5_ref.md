# Week 5 B2: the primary at five runs (T4 baseline, five-run reference), rechecked: B2 and C4 agree

decision.py rerun on C's committed per-model values (scripts/set_b/week4_b2/b2_recheck.py). Route A: C4's input file through decision.py. Route B: the inputs rebuilt from C1's values files, then decision.py. Route C: route B's inputs with the slopes from scipy.stats.linregress. Each cell is the largest relative difference from C4's file over every number in that measure.

| Measure | R_P | R_G | Δ | Norm ratio | Outcome (C4) | A | B | C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | +163.270 [+143.690, +182.850] | +147.834 [+130.489, +165.178] | +15.436 [+12.572, +18.300] | 1.2656 | remains | 2.0e-16 | 5.3e-16 | 7.9e-16 |
| TopK error, k = 16 | +114.311 [+89.790, +138.832] | +97.074 [+72.027, +122.121] | +17.237 [+13.846, +20.629] | 1.2656 | not reproduced | 2.1e-16 | 5.3e-16 | 7.7e-16 |

The count's adversarial-input norm ratio: 1.2434, reached by routes A, B and C with its 20 per-model norms.

Allowed: A exact per model and 1e-15 for the slopes (the machine's BLAS sums in its own order; see the script's docstring), B 1e-12, C 1e-09. Checks passed: 21 of 21.
C1's files are consistent with themselves (200 checks; the largest difference is 0.94 of its limit).

**Read:**

- `scripts/set_b/week5_c5/c4_values_t4x5_ref.csv` at `f989fe8`, SHA-256 `d128bc76b7f49643…`
- `scripts/set_b/week5_c5/c4_primary_t4x5_ref.json` at `f989fe8`, SHA-256 `95d90715eceab3ca…`
- `scripts/set_b/week5_c4/c1_values_t4_ref.csv` at `170db18`, SHA-256 `c2acb39a85f6cc0c…`
- `scripts/set_b/week5_c4/c1_values_t4x5_ref.csv` at `170db18`, SHA-256 `cc4ec88c1e7832ed…`
- `src/iuha/decision.py` at `920ded2` (blob `18d6a2d`; same as its merge `03b4077`: True; working tree clean: True)
