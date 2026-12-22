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

## How much does the choice of epoch matter?

The ratio is the mean error at ε = 0.03 divided by the mean at ε = 0
in the same six networks at each epoch. The final column gives the
minimum and maximum over all 50 epochs in the indicated window.

| Condition | 50 | 75 | 100 | 125 | 150 | Range, 101–150 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standardized | 1.3233 | 1.3124 | 1.3060 | 1.3039 | 1.3031 | 1.3022–1.3060 |
| Rescaled | 1.3207 | 1.2960 | 1.2877 | 1.3050 | 1.2986 | 1.2866–1.3062 |

For each fit, the late decline is 100 × (1 − loss at epoch 150 / loss at
epoch 141). Entries average six individual percentages at each endpoint.
Negative values indicate rising training loss.

| Condition | Mean decline, ε = 0 | Mean decline, ε = 0.03 | Fits with rising loss, ε = 0 / ε = 0.03 |
| --- | ---: | ---: | ---: |
| Standardized | +0.063% | +0.079% | 0/6 and 0/6 |
| Rescaled | −0.281% | +0.062% | 3/6 and 0/6 |

Three rescaled ε = 0 fits had declines of −2.97%, −0.79% and −0.21%.
The largest one-epoch error increase in this group during epochs 101–150
was 4.60%. Dead latents ranged from 54 to 351 over that window and from
97 to 167 at epoch 150. Both ratios stayed above one throughout, but the
rescaled ratio varied more. Read 1.2986 as the value at the specified
stopping epoch. The standardized ratio was more stable over this window.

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
python scripts/set_b/week10_c5_layer3_refit/diagnostics.py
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

The records store individual Slurm job IDs. Array tasks 0 through 5
of 13368431 correspond in order to 13371116, 13371414, 13371608,
13371752, 13371925 and 13368431. Tasks 0–2 cover ε = 0.03 runs 0–2
and tasks 3–5 cover ε = 0 runs 0–2. Each task produced four records.

- [layer3_plan.json](layer3_plan.json) preserves the original pre-merge plan,
  including its waiting status. The [runner](layer3_runner.py) checked
  the merged registration and clean source checkout before execution.
- [refit_pins.json](refit_pins.json) identifies the runner and plan.
  [checkpoint110.json](checkpoint110.json) lists the six model hashes.
- [input_hashes.json](input_hashes.json) identifies the 24 files from the
  job array. [records](records/) stores them by basename. The runner is
  archived for provenance. Repeating GPU execution requires the original
  data, checkpoint cache and source checkout.
