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
