# Week 4 B2: the primary at three runs, rechecked (T4 baseline): B2 and C4 agree

decision.py rerun on C's committed per-model values (scripts/set_b/week4_b2/b2_recheck.py). Route A: C4's input file through decision.py. Route B: the inputs rebuilt from C1's values file, then decision.py. Route C: route B's inputs with the slopes from scipy.stats.linregress. Each cell is the largest relative difference from C4's file over every number in that measure.

| Measure | R_P | R_G | Δ | Norm ratio | Outcome (C4) | A | B | C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | +157.876 [+129.722, +186.030] | +142.796 [+118.026, +167.565] | +15.080 [+11.076, +19.085] | 1.2508 | remains | 3.2e-16 | 3.2e-16 | 7.2e-16 |
| TopK error, k = 16 | +108.959 [+73.646, +144.272] | +92.514 [+56.444, +128.585] | +16.444 [+11.360, +21.528] | 1.2508 | not reproduced | 2.2e-16 | 2.2e-16 | 3.1e-16 |

Allowed: A exact per model and 1e-15 for the slopes (the machine's BLAS sums in its own order; see the script's docstring), B 1e-12, C 1e-09. Checks passed: 19 of 19.
C1's file is consistent with itself (108 checks; the largest difference is 0.88 of its limit).

**Read:**

- `scripts/set_b/week4_c4/c4_values_t4_ref.csv` at `2f4ef4f`, SHA-256 `c6d3169491fb161d…`
- `scripts/set_b/week4_c4/c4_primary_t4_ref.json` at `2f4ef4f`, SHA-256 `0f61791b6c93fa66…`
- `scripts/set_b/week4_c1/c1_values_t4_ref.csv` at `2281ce8`, SHA-256 `82f2a439e443d59e…`
- `src/iuha/decision.py` at `f2f02ff` (blob `9e5bd03`; same as its merge `8187f7e`: True; working tree clean: True)
