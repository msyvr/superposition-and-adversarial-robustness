# ImageNet ResNet-18: preliminary within-series classification

One pretrained model per radius; SAE seeds are not independent network-training replicates. The t intervals describe a four-point trend (2 residual degrees of freedom), not seed-to-seed network uncertainty.

| Measure | R_P | R_G | Delta | Outcome |
| --- | --- | --- | --- | --- |
| count | +0.00020 [-0.02203, +0.02243] | +0.00126 [-0.01734, +0.01986] | -0.00106 [-0.00952, +0.00740] | not reproduced |
| topk | -0.02488 [-0.04730, -0.00247] | -0.02632 [-0.04631, -0.00633] | +0.00144 [-0.00152, +0.00440] | remains |

| L2 radius | Clean accuracy (%) | Mean norm | Count raw | Count rescale | TopK standardized k16 | TopK rescale k16 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 70.24 | 35.3652 | 698.557 | 698.557 | 0.25741 | 0.25480 |
| 1 | 62.68 | 33.9767 | 720.486 | 721.434 | 0.26108 | 0.25703 |
| 3 | 53.25 | 31.0151 | 720.089 | 714.714 | 0.24311 | 0.23851 |
| 5 | 45.93 | 28.8907 | 703.400 | 709.276 | 0.22862 | 0.22428 |

## Convergence and chronology

The dated section was committed and pushed at `d83419f2438c1c6ad771cb5b7faae49b2e4cb65e` before this classification. It records the November 7 capacity prediction and that these measurements precede the formal cross-series sign-difference rule.

Monica's November 15 no-refit decision used the diagnostic after the TopK values had been seen. The endpoint declines are nearly equal. The rescaled range/seed-spread flag remains visible below; it does not represent an outstanding refit instruction after this review.

| Condition | Epsilon0 mean decline | Epsilon5 mean decline | Range/seed spread | Set(b) reference |
| --- | --- | --- | --- | --- |
| standardize | 0.008593 | 0.008336 | 8.604 | 16.955 |
| rescale | 0.008720 | 0.008672 | 9.946 | 5.878 |

![Convergence diagnostic](resnet18_late_decline.png)

No new fit was run. The no-refit reasoning is an inference, not an observed longer-fit result. GPU provenance and the saved-record checks are retained beside this report. No formal capacity-comparison outcome is assigned before the cross-series rule is fixed.
