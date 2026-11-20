# Week 5 B2: the TopK fits' late decline by ε on the five-run NCSA baseline's fits (epochs 41 to 50)

Relative decline of each fit's training loss from epoch 41 to epoch 50: the mean over each ε's ten fits (range in brackets). Seed spread: per model, the absolute difference between seed 1001's and seed 1002's declines, mean (max). Standardize fits are P's: the five NCSA models' own (`ncsa_ref`) at ε = 0 and the registered ones (`t4_ref`) at ε > 0. Rescale fits are G's (`ncsax5_ref`), all twenty. The last column is the same ratio on the registered primary's fits (#72, all twenty models).

## All twenty models (runs 0 to 4; ten fits per ε)

| Condition | k | ε = 0 | ε = 0.01 | ε = 0.02 | ε = 0.03 | Seed spread | ε range / seed spread | Registered fits (#72) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| standardize | 8 | 0.0160 [-0.0169, 0.0464] | 0.0261 [0.0230, 0.0290] | 0.0251 [0.0234, 0.0268] | 0.0231 [0.0200, 0.0266] | 0.0032 (0.0154) | 3.1 | 2.5 |
| standardize | 16 | 0.0839 [0.0759, 0.0905] | 0.0506 [0.0452, 0.0625] | 0.0425 [0.0391, 0.0462] | 0.0401 [0.0373, 0.0427] | 0.0043 (0.0122) | 10.2 | 12.3 |
| standardize | 32 | 0.1135 [0.1006, 0.1248] | 0.0790 [0.0698, 0.0839] | 0.0716 [0.0645, 0.0798] | 0.0602 [0.0532, 0.0681] | 0.0054 (0.0188) | 9.9 | 12.3 |
| rescale | 8 | 0.0474 [0.0372, 0.0558] | 0.0176 [0.0158, 0.0195] | 0.0158 [0.0143, 0.0184] | 0.0149 [0.0111, 0.0171] | 0.0028 (0.0144) | 11.7 | 17.4 |
| rescale | 16 | 0.0582 [0.0501, 0.0668] | 0.0439 [0.0396, 0.0481] | 0.0349 [0.0329, 0.0365] | 0.0335 [0.0322, 0.0362] | 0.0025 (0.0073) | 10.0 | 12.1 |
| rescale | 32 | 0.0982 [0.0845, 0.1072] | 0.0811 [0.0673, 0.0871] | 0.0574 [0.0460, 0.0691] | 0.0441 [0.0364, 0.0525] | 0.0044 (0.0183) | 12.2 | 11.8 |

## The ε = 0 models' mean decline, NCSA against T4

- standardize, k = 16: 0.0839 here, 0.0804 on the T4 models (#72)
- rescale, k = 16: 0.0582 here, 0.0598 on the T4 models (#72)

Files: 40 at revision `d8bc0e094d` of `algoverse-iua/week2-c1-checkpoints`, 25 of them not read by #72. Every file checked out (topk.py v2, 50 epochs, seeds 1001 and 1002, TF32 off, k = 16 errors as committed).
