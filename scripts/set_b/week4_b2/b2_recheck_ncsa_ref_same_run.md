# Week 4 B2: A7's NCSA baseline (P and G from the NCSA-reference run), rechecked: B2 and C4 agree

decision.py rerun on C's committed per-model values (scripts/set_b/week4_b2/b2_recheck.py). Route A: C4's input file through decision.py. Route B: the inputs rebuilt from C1's values files, then decision.py. Route C: route B's inputs with the slopes from scipy.stats.linregress. Each cell is the largest relative difference from C4's file over every number in that measure.

| Measure | R_P | R_G | Δ | Norm ratio | Outcome (C4) | A | B | C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | +165.482 [+136.277, +194.686] | +149.347 [+123.661, +175.034] | +16.134 [+11.857, +20.412] | 1.2548 | remains | 2.9e-16 | 2.9e-16 | 5.7e-16 |
| TopK error, k = 16 | +111.728 [+75.274, +148.182] | +92.703 [+56.680, +128.726] | +19.026 [+13.844, +24.207] | 1.2548 | not reproduced | 3.8e-16 | 3.8e-16 | 3.8e-16 |

The count's adversarial-input norm ratio: 1.2331, reached by routes A, B and C with its 12 per-model norms.

Allowed: A exact per model and 1e-15 for the slopes (the machine's BLAS sums in its own order; see the script's docstring), B 1e-12, C 1e-09. Checks passed: 21 of 21.
C1's files are consistent with themselves (84 checks; the largest difference is 0.92 of its limit).

**Read:**

- `scripts/set_b/week4_c4/c4_values_ncsa_ref_same_run.csv` at `03b43bc`, SHA-256 `d4cf5fe512adbcb2…`
- `scripts/set_b/week4_c4/c4_primary_ncsa_ref_same_run.json` at `03b43bc`, SHA-256 `c9968ddbc4d06ffb…`
- `scripts/set_b/week4_c1/c1_values_ncsa_ref.csv` at `03b43bc`, SHA-256 `1d34009048c99829…`
- `src/iuha/decision.py` at `920ded2` (blob `18d6a2d`; same as its merge `03b4077`: True; working tree clean: True)
