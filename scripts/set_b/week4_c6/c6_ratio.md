# Week 4 C6: count ratio against Figure 8b (layer4.1, raw)

Rule (week 4 C6, applies because Bereska et al. have not said which network their 1x denotes): if Figure 8b's 1x value at epsilon = 0.03 lies within the range of set (b)'s three runs (raw layer4.1 count ratio, clean inputs), their 1x is the standard ResNet-18.

Figure 8b at epsilon = 0.03: 2.7971. Set (b)'s three runs: 5.5237, 5.5606, 6.3030 (range 5.5237 to 6.3030). Inside the range: **no**.

**Conclusion (recorded for week 6): Figure 8b's value lies outside the range of set (b)'s three runs, so the rule does not identify their 1x as the standard ResNet-18.**

Ratio = count of the model trained at epsilon over the epsilon = 0 model with the same training seed. Figure 8b's value is week 2 C4's reading at 1x width.

| epsilon | input | run 0 | run 1 | run 2 | mean (sd) | Figure 8b | difference | relative |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | clean | 3.5400 | 3.3418 | 3.1801 | 3.3540 (0.1802) | 2.1308 | +1.2232 | +57.4% |
| 0.01 | adversarial | 3.4470 | 3.3907 | 3.1532 | 3.3303 (0.1559) | 2.1431 | +1.1872 | +55.4% |
| 0.01 | model | 3.4932 | 3.3661 | 3.1666 | 3.3420 (0.1647) | 2.1370 | +1.2050 | +56.4% |
| 0.02 | clean | 4.4905 | 4.8420 | 5.4468 | 4.9264 (0.4837) | 2.6684 | +2.2580 | +84.6% |
| 0.02 | adversarial | 4.4353 | 4.8879 | 5.2560 | 4.8598 (0.4111) | 2.6504 | +2.2094 | +83.4% |
| 0.02 | model | 4.4628 | 4.8649 | 5.3507 | 4.8928 (0.4446) | 2.6594 | +2.2334 | +84.0% |
| 0.03 | clean | 5.5237 | 5.5606 | 6.3030 | 5.7958 (0.4396) | 2.7971 | +2.9987 | +107.2% |
| 0.03 | adversarial | 5.3763 | 5.5643 | 6.1617 | 5.7008 (0.4101) | 2.7986 | +2.9022 | +103.7% |
| 0.03 | model | 5.4495 | 5.5625 | 6.2318 | 5.7479 (0.4228) | 2.7978 | +2.9501 | +105.4% |

Input: clean = clean-input count; adversarial = adversarial-input count; model = their average (C1's count). Figure 8b columns: clean, adversarial, mean.
