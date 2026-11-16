# Week 4 B2: the primary at three runs (T4 baseline), rechecked: B2 and C4 agree

decision.py rerun on C's committed per-model values (scripts/set_b/week4_b2/b2_recheck.py). Route A: C4's input file through decision.py. Route B: the inputs rebuilt from C1's values files, then decision.py. Route C: route B's inputs with the slopes from scipy.stats.linregress. Each cell is the largest relative difference from C4's file over every number in that measure.

| Measure | R_P | R_G | Δ | Norm ratio | Outcome (C4) | A | B | C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | +157.876 [+129.722, +186.030] | +142.796 [+118.026, +167.565] | +15.080 [+11.076, +19.085] | 1.2508 | remains | 3.2e-16 | 3.2e-16 | 7.2e-16 |
| TopK error, k = 16 | +108.959 [+73.646, +144.272] | +92.514 [+56.444, +128.585] | +16.444 [+11.360, +21.528] | 1.2508 | not reproduced | 2.2e-16 | 2.2e-16 | 3.1e-16 |

The count's adversarial-input norm ratio: 1.2291, reached by routes A, B and C with its 12 per-model norms.

Allowed: A exact per model and 1e-15 for the slopes (the machine's BLAS sums in its own order; see the script's docstring), B 1e-12, C 1e-09. Checks passed: 21 of 21.
C1's files are consistent with themselves (108 checks; the largest difference is 0.88 of its limit).

**Read:**

- `scripts/set_b/week4_c4/c4_values_t4_ref.csv` at `ee29c7a`, SHA-256 `34d99ad189f928f4…`
- `scripts/set_b/week4_c4/c4_primary_t4_ref.json` at `ee29c7a`, SHA-256 `3341446f9b630ed9…`
- `scripts/set_b/week4_c1/c1_values_t4_ref.csv` at `2281ce8`, SHA-256 `82f2a439e443d59e…`
- `src/iuha/decision.py` at `920ded2` (blob `18d6a2d`; same as its merge `03b4077`: True; working tree clean: True)
