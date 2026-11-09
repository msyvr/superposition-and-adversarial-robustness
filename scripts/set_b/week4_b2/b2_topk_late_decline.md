# Week 4 B2: the TopK fits' late decline by ε (epochs 41 to 50)

Relative decline of each fit's training loss from epoch 41 to epoch 50, mean over each ε's six fits (three runs, two seeds; range in brackets). Seed spread: per model, the absolute difference between seed 1001's and seed 1002's declines, mean (max) over the 12 models.

| Condition | k | ε = 0 | ε = 0.01 | ε = 0.02 | ε = 0.03 | Seed spread | ε range / seed spread |
| --- | --- | --- | --- | --- | --- | --- | --- |
| standardize | 8 | 0.0324 [0.0126, 0.0505] | 0.0248 [0.0230, 0.0270] | 0.0246 [0.0234, 0.0268] | 0.0233 [0.0214, 0.0264] | 0.0038 (0.0156) | 2.4 |
| standardize | 16 | 0.0809 [0.0729, 0.0913] | 0.0499 [0.0452, 0.0576] | 0.0414 [0.0391, 0.0462] | 0.0410 [0.0393, 0.0427] | 0.0024 (0.0096) | 17.0 |
| standardize | 32 | 0.1146 [0.1082, 0.1219] | 0.0799 [0.0743, 0.0831] | 0.0694 [0.0645, 0.0777] | 0.0613 [0.0557, 0.0668] | 0.0036 (0.0093) | 14.8 |
| rescale | 8 | 0.0477 [0.0403, 0.0529] | 0.0176 [0.0140, 0.0201] | 0.0159 [0.0150, 0.0167] | 0.0148 [0.0135, 0.0176] | 0.0025 (0.0076) | 13.0 |
| rescale | 16 | 0.0588 [0.0503, 0.0647] | 0.0451 [0.0423, 0.0500] | 0.0347 [0.0334, 0.0372] | 0.0343 [0.0321, 0.0366] | 0.0042 (0.0124) | 5.9 |
| rescale | 32 | 0.1015 [0.0937, 0.1066] | 0.0802 [0.0783, 0.0844] | 0.0519 [0.0449, 0.0628] | 0.0464 [0.0386, 0.0519] | 0.0030 (0.0079) | 18.5 |

Files: 24 at revision `950de36478` of `algoverse-iua/week2-c1-checkpoints`. Every file checked out (topk.py v2, 50 epochs, seeds 1001 and 1002, TF32 off, errors as C1 committed).
