# Week 4 C6: count ratio against Figure 8b (layer4.1, raw)

Rule (week 4 C6, applies because Bereska et al. have not said which network their 1x denotes): if Figure 8b's 1x value at epsilon = 0.03 lies within the range of set (b)'s three runs (raw layer4.1 count ratio, clean inputs), their 1x is the standard ResNet-18.

Figure 8b at epsilon = 0.03: 2.7971. Set (b)'s three runs: 5.4849, 5.6746, 6.2180 (range 5.4849 to 6.2180). Inside the range: **no**.

**Conclusion (recorded for week 6): Figure 8b's value lies outside the range of set (b)'s three runs, so the rule does not identify their 1x as the standard ResNet-18.**

Ratio = each run's count over the mean count of the three epsilon = 0 models (the registered normalization). Figure 8b's value is week 2 C4's reading at 1x width.

| epsilon | input | run 0 | run 1 | run 2 | mean (sd) | Figure 8b | difference | relative |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | clean | 3.5151 | 3.4103 | 3.1373 | 3.3542 (0.1951) | 2.1308 | +1.2234 | +57.4% |
| 0.01 | adversarial | 3.4443 | 3.4088 | 3.1388 | 3.3306 (0.1671) | 2.1431 | +1.1875 | +55.4% |
| 0.01 | model | 3.4796 | 3.4096 | 3.1380 | 3.3424 (0.1804) | 2.1370 | +1.2054 | +56.4% |
| 0.02 | clean | 4.4590 | 4.9412 | 5.3734 | 4.9245 (0.4574) | 2.6684 | +2.2561 | +84.6% |
| 0.02 | adversarial | 4.4319 | 4.9140 | 5.2320 | 4.8593 (0.4028) | 2.6504 | +2.2089 | +83.3% |
| 0.02 | model | 4.4454 | 4.9276 | 5.3024 | 4.8918 (0.4296) | 2.6594 | +2.2324 | +83.9% |
| 0.03 | clean | 5.4849 | 5.6746 | 6.2180 | 5.7925 (0.3805) | 2.7971 | +2.9954 | +107.1% |
| 0.03 | adversarial | 5.3722 | 5.5940 | 6.1335 | 5.6999 (0.3916) | 2.7986 | +2.9013 | +103.7% |
| 0.03 | model | 5.4284 | 5.6342 | 6.1756 | 5.7461 (0.3860) | 2.7978 | +2.9483 | +105.4% |

Input: clean = clean-input count; adversarial = adversarial-input count; model = their average (C1's count). Figure 8b columns: clean, adversarial, mean.
