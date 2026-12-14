# Week 9 Z3: MadryLab's CIFAR-10 ResNet-50s, clean top-1 on the 10,000 test images

Device cpu, torch 2.14.1+cpu, TF32 off. A model more than 1 point from its published clean accuracy fails and is not measured.

| l2 epsilon | file | clean top-1 % | published % | difference | passes |
| --- | --- | --- | --- | --- | --- |
| 0 | cifar_nat.pt | 95.25 | 95.25 | +0.00 | yes |
| 0.25 | cifar_l2_0_25.pt | 92.77 | 92.77 | +0.00 | yes |
| 0.5 | cifar_l2_0_5.pt | 90.83 | 90.83 | +0.00 | yes |
| 1.0 | cifar_l2_1_0.pt | 81.62 | 81.62 | +0.00 | yes |
