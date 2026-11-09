# Week 5 A5 exploratory mean-removed count

The dated section in `docs/prereg.md` describes the test and its 48-fit budget. The runner reuses the C1 image order, attack, model loader and count implementation. It pins the Hugging Face revision for both models and the raw C1 comparison records. Each completed model has a separate JSON with four fits, its two mean-energy shares, and the differences between regenerated and recorded channel means.

After protocol review, run from the repository root on a single CUDA platform with Torch and the C1 dependencies installed. Use a dedicated output directory and set `HF_TOKEN` or supply `--token-file`. Keep caches and temporary files on the designated research disk.

```sh
uv run --with torchvision --with nnsight --with huggingface_hub python scripts/exact/week5_a5/run.py --work PATH_TO_WORK
```

The runner refuses to start from an uncommitted protocol or to mix saved results from different execution settings. A restart reuses completed model records, then writes the full twelve-model table. Use that table to compare the raw and centered count changes across ε and to report the mean-energy shares. Report any platform and activation-statistic discrepancies alongside the comparison.

The slope summary normalizes each count by its own epsilon-zero mean, uses a paired centered-minus-raw slope, and reports the slope of the clean/adversarial mean energy share. The runner covers the initial 12 models. Extend its pinned manifest once X2 and their C1 measurements are available, retaining the initial output separately.
