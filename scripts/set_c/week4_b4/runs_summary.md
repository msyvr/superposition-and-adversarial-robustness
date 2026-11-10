# Set (c)'s six models: training records (week 4, B4)

From `algoverse-iua/week2-c1-checkpoints` at revision `e8b7fc6133`. Accuracy is on the real CIFAR-10 test set (10,000 images); chance is 10%. The model measured is `model.pt`, after epoch 200.

| Set | Run (seed) | Epoch 30 | Final, epoch 200 | Best epoch | Authors' attack, ε = 0.01 | Authors' attack, ε = 0.02 | Authors' attack, ε = 0.03 | Hours | model.pt SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| robust_CIFAR | 0 (42) | 70.00% | 79.21% | 160 (79.67%) | 19.33% | 1.87% | 0.44% | 3.13 | `0409da6b2b69` |
| robust_CIFAR | 1 (43) | 62.30% | 79.60% | 154 (80.01%) | 19.69% | 2.03% | 0.47% | 3.13 | `47bd15436219` |
| robust_CIFAR | 2 (44) | 56.15% | 79.69% | 161 (80.00%) | 20.69% | 2.32% | 0.44% | 3.15 | `f1e570e06c8a` |
| non_robust_CIFAR | 0 (42) | 70.06% | 82.70% | 151 (83.17%) | 0.00% | 0.00% | 0.00% | 3.54 | `2e80126ad222` |
| non_robust_CIFAR | 1 (43) | 48.32% | 83.19% | 126 (83.56%) | 0.00% | 0.00% | 0.00% | 3.57 | `bb25f8ad7c83` |
| non_robust_CIFAR | 2 (44) | 60.54% | 82.74% | 145 (83.24%) | 0.00% | 0.00% | 0.00% | 3.55 | `42fd5c8cb0fc` |

| Set | Final accuracy, mean ± SD across 3 seeds |
| --- | --- |
| robust_CIFAR | 79.50% ± 0.26 |
| non_robust_CIFAR | 82.88% ± 0.27 |

Checks against the registered settings, commit `29dfad6` and the training files' SHA-256: every run matches.
