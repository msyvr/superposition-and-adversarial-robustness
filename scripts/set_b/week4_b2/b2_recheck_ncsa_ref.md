# Week 4 B2: A7's NCSA baseline (registered P values), rechecked: B2 and C4 agree

decision.py rerun on C's committed per-model values (scripts/set_b/week4_b2/b2_recheck.py). Route A: C4's input file through decision.py. Route B: the inputs rebuilt from C1's values files, then decision.py. Route C: route B's inputs with the slopes from scipy.stats.linregress. Each cell is the largest relative difference from C4's file over every number in that measure.

| Measure | R_P | R_G | Δ | Norm ratio | Outcome (C4) | A | B | C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | +164.384 [+134.754, +194.015] | +149.347 [+123.661, +175.034] | +15.037 [+10.472, +19.602] | 1.2548 | remains | 2.1e-16 | 2.1e-16 | 8.4e-16 |
| TopK error, k = 16 | +111.979 [+75.537, +148.421] | +92.703 [+56.680, +128.726] | +19.276 [+14.162, +24.391] | 1.2548 | not reproduced | 5.0e-16 | 5.0e-16 | 8.8e-16 |

The count's adversarial-input norm ratio: 1.2331, reached by routes A, B and C with its 12 per-model norms.

Allowed: A exact per model and 1e-15 for the slopes (the machine's BLAS sums in its own order; see the script's docstring), B 1e-12, C 1e-09. Checks passed: 21 of 21.
C1's files are consistent with themselves (165 checks; the largest difference is 0.92 of its limit).

**Read:**

- `scripts/set_b/week4_c4/c4_values_ncsa_ref.csv` at `03b43bc`, SHA-256 `659a221f7bbe3ef4…`
- `scripts/set_b/week4_c4/c4_primary_ncsa_ref.json` at `03b43bc`, SHA-256 `6a6dc5bc970baf57…`
- `scripts/set_b/week4_c1/c1_values_ncsa_ref.csv` at `03b43bc`, SHA-256 `1d34009048c99829…`
- `scripts/set_b/week4_c1/c1_values_t4_ref.csv` at `03b43bc`, SHA-256 `d698385a8e9f56f3…`
- `src/iuha/decision.py` at `920ded2` (blob `18d6a2d`; same as its merge `03b4077`: True; working tree clean: True)
