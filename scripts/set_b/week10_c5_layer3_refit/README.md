# Does the layer3.1 endpoint difference persist at 150 epochs?

The increase in TopK reconstruction error at k = 16 persists in both conditions.
With another 100 epochs of training, it narrows from 32.33% to 30.32%
after standardization and from 32.07% to 29.86% after global rescaling.
The 24 refits reproduce every original epoch-50 error exactly.

## Set (b) endpoint comparison · December 21, 2026

| Condition | Epoch | ε = 0 | ε = 0.03 | Difference | Relative change | Separation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standardized | 50 | 0.0962235 | 0.1273340 | +0.0311105 | +32.33% | +0.0271319 |
| Standardized | 150 | 0.0952383 | 0.1241100 | +0.0288717 | +30.32% | +0.0252363 |
| Rescaled | 50 | 0.0965118 | 0.1274654 | +0.0309537 | +32.07% | +0.0269667 |
| Rescaled | 150 | 0.0957457 | 0.1243331 | +0.0285874 | +29.86% | +0.0220547 |

Each endpoint averages three CIFAR-10 ResNet-18 networks, each measured with
reader seeds 1001 and 1002. The two seeds share a network. Relative change
divides the difference by the ε = 0 mean at the same epoch. Separation is
the smallest ε = 0.03 error minus the largest ε = 0 error. Every high-radius
fit had higher error than every zero-radius fit within each row.

The 50-epoch rows describe both the original measurements (#103) and the
same checkpoint in the longer runs. The mean absolute gap shrank by 0.0022389
and 0.0023663 respectively. Four logged activation norms differ from the
originals by at most 4.9 × 10⁻¹⁵. The replay records these differences separately.

Only the endpoints were refit. The two intermediate radii, 0.01 and 0.02,
retain their original 50-epoch measurements. This comparison gives no
four-radius slope at 150 epochs, no earlier-stage outcome label and no
guarantee of convergence. It does not identify a cause for the rise.

## Why this stage

The team adopted the [late-decline rule](../../../docs/prereg.md) in #110
after seeing all four stage reports and their diagnostics and before the
longer fits. The rule is retrospective for the stage selection.

Decline is the fractional loss decrease from epoch 41 to 50. For each
condition we subtract the mean decline at ε = 0.03 from that at ε = 0
and divide by the mean absolute difference between seeds across all
twelve networks. A difference larger than one spread in magnitude triggers
a refit if its direction could carry the reported slope interval across
zero. Either condition triggers both. The median calculation replaces
both means with medians as a sensitivity check.

| Stage | Standardized, mean (median) | Rescaled, mean (median) | Decision under means |
| --- | ---: | ---: | --- |
| ReLU | +2.54 (+2.21) | −0.69 (+2.52) | No refit |
| layer1.1 | −0.61 (−0.48) | +0.76 (+0.27) | No refit |
| layer2.1 | −1.76 (−1.87) | +0.20 (+1.73) | No refit |
| layer3.1 | −5.98 (−8.05) | +5.11 (+34.57) | Refit both conditions |

At layer3.1 the standardized difference points toward zero. The rescaled
difference points away. At layer2.1 the rescaled range over all four
radius means is 2.27 spreads. Only the endpoint means determine the call.
At ReLU a single rising loss strongly affects the rescaled mean. The median
changes the direction there but still gives no refit.

## Offline verification

Run from the repository root with Python and the project test environment.

```sh
python scripts/set_b/week10_c5_layer3_refit/replay.py
python -m pytest -q tests/test_week10_c5_layer3_refit.py
```

The replay reads the original four stage reports and their pinned records,
checks the new records against the execution inputs and compares the
reconstructed decisions and endpoint errors with [summary.json](summary.json).
No model downloads or GPU are needed.

## Execution record

NCSA array 13368431 used six checkpoints, two conditions and two seeds,
all 640,000 rows from 10,000 test images, an NVIDIA A100 80GB PCIe,
PyTorch 2.6.0+cu124 and TF32 off. Each fit ran for 150 epochs with
measurements at 50 and 150. The repository revision was
`2aea72a3e452e6050f640806d605860361c4f82a`.

- [layer3_plan.json](layer3_plan.json) preserves the original pre-merge plan,
  including its waiting status. The [runner](layer3_runner.py) checked
  the merged registration and clean source checkout before execution.
- [refit_pins.json](refit_pins.json) identifies the runner and plan.
  [checkpoint110.json](checkpoint110.json) lists the six model hashes.
- [input_hashes.json](input_hashes.json) identifies the 24 files from the
  job array. [records](records/) stores them by basename. The runner is
  archived for provenance. Repeating GPU execution requires the original
  data, checkpoint cache and source checkout.
