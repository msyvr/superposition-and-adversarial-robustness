# Week 5 A5 exploratory mean-removed count

The dated section in `docs/prereg.md` describes the test and its 48-fit budget. The runner reuses the C1 image order, attack, model loader and count implementation. It pins the Hugging Face revision for both models and the raw C1 comparison records. Each completed model has a separate JSON with four fits, its two mean-energy shares, and the differences between regenerated and recorded channel means.

After protocol review, run from the repository root on a single CUDA platform with Torch and the C1 dependencies installed. Use a dedicated output directory and set `HF_TOKEN` or supply `--token-file`. Keep caches and temporary files on the designated research disk.

```sh
uv run --with torchvision --with nnsight --with huggingface_hub python scripts/exact/week5_a5/run.py --work PATH_TO_WORK
```

The runner refuses to start from an uncommitted protocol or to mix saved results from different execution settings. A restart reuses completed model records, then writes the full twelve-model table. Use that table to compare the raw and centered count changes across ε and to report the mean-energy shares. Report any platform and activation-statistic discrepancies alongside the comparison.

The slope summary normalizes each count by its own epsilon-zero mean, uses a paired centered-minus-raw slope, and reports the slope of the clean/adversarial mean energy share. The runner covers the initial 12 models. Extend its pinned manifest once X2 and their C1 measurements are available, retaining the initial output separately.

## Initial 12-model result

All 48 exploratory fits completed using the reviewed protocol from #48. The per-model records use an RTX 3050 with Torch 2.11.0+cu130 and both TF32 flags off. Inputs were regenerated from the pinned C1 models, order and attack settings. Compared with the A100 C1 records, the largest per-channel mean discrepancy was about 5.6e-8 on clean inputs and 4.02e-4 on adversarial inputs. PGD draws and numerical arithmetic can differ across GPUs, so the comparison pairs model and input conventions while also spanning an execution-platform difference.

| Slope across training epsilon | Estimate | 95% t interval |
| --- | ---: | ---: |
| C1 raw count, normalized | 157.88 | [129.72, 186.03] |
| Mean-removed count, normalized | 116.10 | [87.80, 144.39] |
| Paired centered minus raw | -41.78 | [-51.83, -31.73] |
| Mean-energy share | 2.385 | [-1.392, 6.162] |

The normalized count slope is about 26.5% smaller after centering and remains positive. Each count is normalized by its own epsilon-zero mean. Centering raises the mean count at every epsilon in this grid, including from 54.19 to 83.39 at epsilon zero. The lower normalized slope therefore describes a smaller relative rise. The mean-energy shares average 0.290, 0.464, 0.421 and 0.384 across the four epsilon groups. The linear interval includes zero and the group means peak at epsilon 0.01.

![Normalized count and mean-energy share](results_12/mean_removed_slopes.png)

Each point is one model, with training epsilon on both horizontal axes. The left compares the normalized counts and the right shows mean-energy share. Lines are ordinary least-squares fits. These are exploratory results for the original 12 models. The extension to 20 models follows X2 and its C1 readouts.

The verifier replays the model averages, all four slopes and their intervals from the saved results using SciPy's regression implementation:

    python scripts/exact/week5_a5/verify_results.py scripts/exact/week5_a5/results_12 PATH_TO_OUTPUT

## Twenty-model X2 extension

The eight X2 models add 32 exploratory fits. The registered C1 inputs are
pinned at Hub revision e8b7fc6. The original twelve records retain their own
revision and execution commit. Both batches used the same RTX 3050, Torch
2.11.0+cu130 and TF32 settings. Centered fits regenerate activations locally.
Against C1, the largest absolute per-channel mean discrepancy was 6.85e-8
on clean inputs and 4.56e-4 on adversarial inputs.

| Slope across training epsilon | Estimate | 95% t interval |
| --- | ---: | ---: |
| C1 raw count, normalized | 163.27 | [143.69, 182.85] |
| Mean-removed count, normalized | 121.90 | [101.92, 141.88] |
| Paired centered minus raw | -41.37 | [-47.85, -34.88] |
| Mean-energy share | 2.635 | [-0.039, 5.310] |

Centering lowers the normalized slope by 25.3%. The centered slope stays
positive. In count units, the endpoint rise is 311.93 centered and 265.18
raw. Centering raises the baseline from 53.06 to 81.21, which matters for
the relative slope comparison. Mean-energy shares are 0.288, 0.465, 0.425 and
0.389 at training epsilon 0, 0.01, 0.02 and 0.03. The share peaks at 0.01,
and its slope's 95% interval includes zero.

The plot shows training epsilon on both horizontal axes. The left compares
normalized counts, and the right shows the mean-energy share. Each point is
a model. This is an exploratory comparison of fitted counts.

![Twenty-model normalized count and mean-energy share](results_20/mean_removed_slopes.png)

On the original CUDA platform, the runner reproduces the extension from the
pinned inputs. The verifier replays its aggregation from the saved records.

    python scripts/exact/week5_a5/run_x2.py --work PATH_TO_C1_WORK --out PATH_TO_OUTPUT
    python scripts/exact/week5_a5/verify_results.py scripts/exact/week5_a5/results_20 PATH_TO_OUTPUT --runs-per-epsilon 5
