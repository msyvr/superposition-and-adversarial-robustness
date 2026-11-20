# Week 5 B2: the NCSA baseline at five runs (five-run NCSA reference), rechecked: B2 and C4 agree

decision.py rerun on C's committed per-model values (scripts/set_b/week4_b2/b2_recheck.py). Route A: C4's input file through decision.py. Route B: the inputs rebuilt from C1's values files, then decision.py. Route C: route B's inputs with the slopes from scipy.stats.linregress. Each cell is the largest relative difference from C4's file over every number in that measure.

| Measure | R_P | R_G | Δ | Norm ratio | Outcome (C4) | A | B | C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | +167.830 [+147.560, +188.100] | +151.679 [+133.804, +169.553] | +16.151 [+13.160, +19.143] | 1.2676 | remains | 5.4e-16 | 5.4e-16 | 1.1e-15 |
| TopK error, k = 16 | +117.538 [+92.215, +142.861] | +98.032 [+72.831, +123.234] | +19.506 [+16.083, +22.928] | 1.2676 | not reproduced | 2.3e-16 | 3.5e-16 | 3.5e-16 |

The count's adversarial-input norm ratio: 1.2453, reached by routes A, B and C with its 20 per-model norms.

Allowed: A exact per model and 1e-15 for the slopes (the machine's BLAS sums in its own order; see the script's docstring), B 1e-12, C 1e-09. Checks passed: 21 of 21.
C1's files are consistent with themselves (194 checks; the largest difference is 0.94 of its limit).

**Read:**

- `scripts/set_b/week5_c5/c4_values_ncsax5_ref.csv` at `76035a5`, SHA-256 `d07afb89424255bd…`
- `scripts/set_b/week5_c5/c4_primary_ncsax5_ref.json` at `76035a5`, SHA-256 `9cb7ee1609ac8578…`
- `scripts/set_b/week5_c4/c1_values_ncsa_ref.csv` at `76035a5`, SHA-256 `0ff9f529d43474a8…`
- `scripts/set_b/week5_c4/c1_values_t4_ref.csv` at `170db18`, SHA-256 `c2acb39a85f6cc0c…`
- `scripts/set_b/week5_c4/c1_values_ncsax5_ref.csv` at `76035a5`, SHA-256 `83e4b9833eba91a6…`
- `src/iuha/decision.py` at `727144b` (blob `18d6a2d`; same as its merge `03b4077`: True; working tree clean: True)
