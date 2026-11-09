# Week 4 C3: calibration (layer4.1, clean inputs)

| | run 0 | run 1 | run 2 | mean |
| --- | --- | --- | --- | --- |
| mean norm, epsilon = 0 | 5.0117 | 5.0010 | 5.0069 | 5.0065 |
| mean norm, epsilon = 0.03 | 6.3328 | 6.1560 | 6.2972 | 6.2620 |
| clean count (raw), epsilon = 0 | 53.6260 | 55.1127 | 53.2775 | 54.0054 |
| clean count (raw), epsilon = 0.03 | 296.2132 | 306.4606 | 335.8059 | 312.8265 |

- Norm ratio (epsilon = 0.03 over 0): **1.2508**; P5's grid 0.5, 1, 2, 4
- Observed change in the clean count: **+258.8211**
- P5's curve at the ratio: 61.1156 (at c = 1: 54.5928)
- Predicted change from scale alone: **+6.5228** (+11.9%)
- Predicted / observed: **0.0252** (threshold 0.5)

**Rule:** scale accounts at most for the sign of the published result; the paper says so.

GPU: NVIDIA A100-SXM4-80GB. calibration.py 2026-11-03 v1.
