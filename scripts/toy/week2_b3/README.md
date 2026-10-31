# Week 2, task B3: the toy autoencoder, and P3

`p3.py` runs the count autoencoder, `count.py` (task C3), on every standard-arm model of B1's grid and then checks P3. It writes `p3.json` beside itself.

```
uv run python scripts/toy/week2_b3/p3.py
```

**What is measured.** For each of B1's 300 standard-arm models (30 sparsities, restarts 1 to 10), the hidden codes h = W x of the first 10,000 inputs that B1's code statistics read (seed `measure_seed_offset + restart`, batches in order). On those codes, count.py's count with a 200-atom dictionary, in its three conditions:

- raw;
- global rescale, to the standard arm's mean code norm at the same sparsity (B1's `code_mean_norm_mean`);
- per-channel standardized.

Each condition is fitted at autoencoder seeds s1 and s2 (1001 and 1002, task C3's seeds), and a model's count in a condition is the mean over the two. The values are in `config.toml`, section `[toy_p3]`. A model is fitted only from the weights file whose sha256 B1 recorded. P3 is the Spearman correlation of the raw count with the stored count across all sparsities and restarts, with average ranks for ties, and it passes at 0.9 or above.

**count.py.** From `origin/ashlesha/week2-c3` (commit `e3c3e63`; version "count.py 2026-10-24 v1", sha256 `92e7e69b…f512` in `p3.json`), merged into this branch for B3. Its loss and count were checked against Bereska et al.'s code at commit `acd8e776` of [leonardbereska/superposition-measurement](https://github.com/leonardbereska/superposition-measurement):

- `experiments/adversarial/sae.py:163` is `sparsity_loss = l1_lambda * activations.abs().mean()`, the mean over batch and atoms, as in count.py;
- `experiments/adversarial/evaluation.py:85,122-143` computes the count as count.py does: activations summed over positions, then the mean absolute activation per atom, then the exponential of the entropy, with 1e-10 smoothing.

**count.py on main (2026-10-30).** count.py merged by pull request #12 (commit `7b8ff07`) as `src/iuha/measures/count.py`, version "count.py 2026-10-28 v2", and the code here now imports that module; the copy under `src/iuha/measure/` is gone. `p3.json` was made with v1 and is not rerun. v2 changes no step of the fit or the count: it adds a round-off tolerance to the standardized condition's test for a constant channel, an error when no epoch improves on the initial loss, and the final state's checksum in the fit record. Rechecked on three models (S = 0, restart 1; S = 0.6961, restart 5; S = 0.9, restart 10), all three conditions at both seeds: v2's 18 counts equal `p3.json`'s exactly, with the same epochs run and atoms firing.

## Result

**P3: fail.** The Spearman correlation of the raw count with the stored count, across all 300 models, is **0.551**, against the registered 0.9.

By the research doc's table (week 2, "If you observe X, do Y"), this is recorded and posted. The count is reported as not validated at this size, and its real-network results are read as reproduction only. Nothing was tuned toward a pass: the autoencoder's settings are the contract's.

**Why: the count saturates at twice the hidden width.**

- **Up to S = 0.2721** the raw count rises with the stored count: 11.4 to 23.7, against 16.5 to 28.6.
- **From S = 0.3277 on**, 480 of the 500 raw fits have exactly 40 of the 200 atoms firing, and the mean raw count is 39.4 to 40.0 at every sparsity except two. Meanwhile the stored count rises from 31.8 to 95.6.
- **The two exceptions** are S = 0.3790 and 0.4264. There some fits use up to 87 atoms, and the mean raw count dips to 38.9 and 34.8.

40 is twice the hidden width, 20. That is consistent with a dictionary of one positive and one negative atom per hidden dimension, which a tied ReLU autoencoder needs to reconstruct codes of either sign. This reading is not tested here.

| S | Stored count | Raw | Global rescale | Standardized |
| --: | --: | --: | --: | --: |
| 0.0000 | 16.5 | 11.36 | 11.35 | 40.00 |
| 0.1468 | 22.0 | 14.46 | 14.47 | 40.00 |
| 0.2721 | 28.6 | 23.67 | 23.67 | 40.00 |
| 0.3277 | 31.8 | 39.86 | 39.86 | 40.00 |
| 0.4264 | 38.6 | 34.81 | 34.83 | 40.00 |
| 0.5106 | 40.0 | 39.99 | 39.99 | 40.00 |
| 0.7407 | 42.3 | 39.72 | 39.72 | 39.73 |
| 0.8257 | 64.2 | 39.97 | 39.97 | 39.98 |
| 0.9000 | 95.6 | 39.99 | 39.99 | 40.00 |

Means over ten restarts at selected sparsities. Every sparsity is in `p3.json`, field `by_sparsity`, and every fit in `models[*].fits`.

**Recorded, not decided on.**

| Correlation with the stored count | Spearman |
| :-- | --: |
| Global rescale | 0.556 |
| Per-channel standardized | −0.526 (40.0 at every sparsity, S = 0 included) |
| Raw, seed 1001 alone | 0.543 |
| Raw, seed 1002 alone | 0.543 |

The global rescale tracks the raw count closely, as expected on the standard arm, whose scale factor is near 1.

**The fits.** 1,800 fits; 1,771 stopped early at patience 50, after 149 to 800 epochs; 4.7 CPU-hours on 8 processes, about 36 minutes.

**Provenance.**

- The run used commit `4c4cbaa` with no uncommitted changes (`p3.json`, field `code`).
- It read B1's `scripts/toy/week2_b1/standard_grid.json`, sha256 `5c8531f0fe6a098f99d3373d6593996bcf0a7b690c12b909a5f398593fadd1a0`.
- The per-model state files under `states/toy/p3/` were caches and were not kept; every fit is in `p3.json`.

**For week 3.** The global rescale's reference is B1's `code_mean_norm_mean`, the mean over ten restarts of each model's mean code norm on 102,400 inputs, rather than the norm of the 10,000 fitted codes. The two differ by 0.1 to 0.5 percent. The adversarial arm's rescale must use the same reference.

The code is `src/iuha/toy/p3.py` (tested in `tests/test_toy_p3.py`) and this folder's script (`tests/test_toy_p3_script.py`).
