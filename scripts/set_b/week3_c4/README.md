# Week 3 C4: P5, the count's response to activation scale

P5 (`docs/prereg.md`, section 4) measures, on one ε = 0 model of set (b) (run 0, layer4.1, clean inputs), how the
effective count and the normalized TopK error respond when the activations are multiplied by c in {0.5, 1, 2, 4},
with five autoencoder seeds each.

- **Predictions 1, 2 and 4 (the count):** `p5_count.py`; results in `p5_counts.md`, `p5_counts.csv` and
  `p5_outcome.json`. Week 4 C3 reads P5's count curve from `p5_counts.csv`.
- **Prediction 3 (the TopK error):** `p5_topk.py`; results in `p5_topk.md`, `p5_topk.csv` and
  `p5_topk_outcome.json`, below.

## Prediction 3: the normalized TopK error against scale

Registered prediction: the normalized TopK error does not change with c. Criterion and condition fixed before any fit
in `docs/prereg.md`, section dated 2026-11-08 (approved by the mentor on 2026-11-06; commit `5ccc005`): every c within
5 percent of c = 1, each the five-seed mean, with the Welch interval beside it as a description only; raw activations
multiplied by c.

| c | Mean error (k = 16) | SD | Relative to c = 1 |
| --- | --- | --- | --- |
| 0.5 | 0.019707 | 0.000312 | +0.81% |
| 1 | 0.019548 | 0.000380 | 0 |
| 2 | 0.019205 | 0.000242 | −1.76% |
| 4 | 0.019099 | 0.000209 | −2.30% |

**Prediction 3 holds:** every c is within 5 percent of c = 1 (the largest difference is −2.30%, at c = 4).

Described beside it (not the criterion): the Welch t interval for the error at c = 4 minus c = 0.5 is −0.000608
[−0.001005, −0.000211], which excludes zero. Over the factor-of-eight range the error falls slightly but
consistently, by about 3 percent, a change the 5 percent criterion treats as no change. By inference, this small,
consistent dependence on scale fits the optimizer effect described in
[#47](https://github.com/msyvr/iuha/pull/47): Adam's bias steps make TopK fits depend slightly on the activations'
scale.

**How.** `p5_topk.py --stage fit`: P5's clean layer4.1 activations of the ε = 0 run 0 model (160,000 rows × 512
channels, sha256 `fcdeb675…`), multiplied by c in {0.5, 1, 2, 4}, raw condition; `topk.measure_topk` at k = 16
(`topk.py 2026-11-03 v2`, every fit all 50 epochs) at P5's five seeds (1001–1005), 20 fits; each fit's error is the
fraction of variance unexplained over every row. Colab A100-SXM4-80GB, torch 2.11.0+cu130, TF32 off. Each fit is on
Hugging Face at `week3_c4/p5/cifar10_resnet18/batch128/eps_0.0/run_0/layer4.1/c<c>_topk_k16/seed_<s>/fit.json`.
`p5_topk.py --stage report` writes `p5_topk.md`, `p5_topk.csv` and `p5_topk_outcome.json` (the outcome, the Welch
interval, the relative differences).

As a cross-check, the c = 1 fits at seeds 1001 and 1002 average 0.01924, matching C1's TopK error for the same model
(rescale condition, scale factor 0.999): 0.0192.

```bash
uv run --with huggingface_hub --with scipy python scripts/set_b/week3_c4/p5_topk.py --stage fit      # GPU
uv run --with huggingface_hub --with scipy python scripts/set_b/week3_c4/p5_topk.py --stage report   # no GPU
```