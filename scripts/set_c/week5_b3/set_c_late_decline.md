# Week 5 B3: set (c)'s TopK fits' late decline by group (epochs 41 to 50)

Relative decline of each fit's training loss from epoch 41 to epoch 50: the mean over each group's six fits (range in brackets). Seed spread: per model, the absolute difference between the two seeds' declines, mean (max). The last column is set (b)'s ratio at k = 16 (week 4 B2), which triggered its 150-epoch refit.

| Condition | k | robust_CIFAR | non_robust_CIFAR | Seed spread | Difference / seed spread | Set (b), k = 16 |
| --- | --- | --- | --- | --- | --- | --- |
| standardize | 8 | 0.0328 [0.0299, 0.0357] | 0.0622 [0.0381, 0.0942] | 0.0140 (0.0410) | 2.1 |  |
| standardize | 16 | 0.0733 [0.0635, 0.0826] | 0.0436 [-0.1492, 0.2659] | 0.1183 (0.2595) | 0.3 | 17.0 |
| standardize | 32 | 0.1131 [0.0982, 0.1213] | 0.1248 [0.1147, 0.1407] | 0.0084 (0.0175) | 1.4 |  |
| rescale | 8 | 0.0364 [0.0252, 0.0429] | 0.0628 [0.0504, 0.0707] | 0.0094 (0.0204) | 2.8 |  |
| rescale | 16 | 0.0539 [0.0465, 0.0635] | 0.0507 [-0.2561, 0.1952] | 0.0852 (0.3526) | 0.0 | 5.9 |
| rescale | 32 | 0.0938 [0.0831, 0.0996] | 0.1161 [0.0992, 0.1341] | 0.0116 (0.0245) | 1.9 |  |

Stability of the same fits: dead latents after epoch 50 (mean over the group's six fits), the fits whose loss rose by more than 5% between two epochs in the window, and the range of the six fits' errors.

| Condition | k | robust: dead | robust: fits with a rise | robust: error | non_robust: dead | non_robust: fits with a rise | non_robust: error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| standardize | 8 | 1418 | 0 of 6 | 0.0366 to 0.0443 | 3103 | 0 of 6 | 0.0115 to 0.0125 |
| standardize | 16 | 9 | 0 of 6 | 0.0236 to 0.0276 | 1548 | 5 of 6 | 0.0078 to 0.0090 |
| standardize | 32 | 11 | 0 of 6 | 0.0116 to 0.0139 | 0 | 0 of 6 | 0.0043 to 0.0052 |
| rescale | 8 | 18 | 0 of 6 | 0.0295 to 0.0324 | 2490 | 0 of 6 | 0.0104 to 0.0113 |
| rescale | 16 | 4 | 0 of 6 | 0.0214 to 0.0234 | 1142 | 1 of 6 | 0.0074 to 0.0100 |
| rescale | 32 | 45 | 0 of 6 | 0.0115 to 0.0129 | 47 | 0 of 6 | 0.0039 to 0.0044 |

Files: 12 at revision `72c569ae18` of `algoverse-iua/week2-c1-checkpoints`. Every file checked out (topk.py v2, 50 epochs, seeds 1001 and 1002, TF32 off, k = 16 errors as committed).
