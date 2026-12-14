# Layer2.1 TopK: saved-record secondary summary

AI-assisted analysis prepared December 12, 2026; publication readiness checked December 13. Author review pending. This is a numeric summary, not an outcome classification or a refit decision.

## Inputs and replay

The 24 small source records are included under `records/`, with exact raw SHA-256 pins and execution checks in `validation_manifest.json`. They are from Hugging Face revision `58df7411ba7dfba316b5e4efd2c3cc9adaad3e2e` in `algoverse-iua/week2-c1-checkpoints`.

There are twelve trained networks: three runs at each training radius 0, 0.01, 0.02 and 0.03. Each has two conditions and two SAE seeds at k=8,16,32, for 144 fits. All use execution source `9214f820005753f5d75a84bdee2cb63fcee39c01`, all 2,560,000 layer2.1 rows, NVIDIA A100 80GB PCIe, Torch 2.6.0+cu124, TF32 off and 50 epochs.

Each network score averages its two SAE seeds, then divides by the same condition's mean score over the three zero-radius networks. Normalized OLS slope intervals use twelve networks and ten residual degrees of freedom. The paired P-G slope uses per-network differences, rather than subtracting independent marginal intervals.

From the repository root:

```sh
uv run python scripts/set_b/week9_c5_layer2_topk/replay.py
uv run python scripts/set_b/week9_c5_layer2_topk/independent_check.py
uv run python scripts/set_b/week9_c5_layer2_topk/plot.py
```

No GPU, Hub token, network, model weights or activations are needed. `replay.py` uses the repository's existing decision and B2 diagnostic helpers. `independent_check.py` instead uses explicit design-matrix least squares and residual t intervals on the pinned raw values. The task-scoped `.gitattributes` preserves raw input JSON bytes across line-ending conventions. Helper source hashes are LF-normalized; the replay script records its own raw source hash separately.

## Numerical observations

| k=16 quantity | Standardized P | Globally rescaled G |
|---|---:|---:|
| Normalized slope | -11.1663 | -10.4701 |
| 95% t interval | [-16.3358, -5.9968] | [-15.8129, -5.1273] |
| Endpoint score ratio, radius 0.03 / radius 0 | 0.63885 | 0.65563 |
| Relative endpoint fall | 36.1% | 34.4% |

The paired normalized slope difference P-G is -0.6962 [-1.5953, 0.2028]. Its interval includes zero; this is not an equivalence result.

At k=8 both conditions also have negative slope intervals. At k=32 neither condition resolves a nonzero trend: P is -1.5977 [-8.6150, 5.4196], and G is -0.1749 [-8.4486, 8.0989]. The k=16 result must not be generalized to every k.

## Convergence qualification

All 144 fits have positive relative training-loss declines from epoch 41 to epoch 50. For k=16, the per-radius mean decline spans 0.380-0.584% standardized and 0.405-0.566% rescaled. The range across radii divided by mean within-network SAE-seed spread is 2.342 and 2.267, respectively.

These are training diagnostics, not bounds on future reconstruction errors or proof that 50 epochs is sufficient. No automatic refit decision or outcome label is assigned. The measured values and all sensitivity-k results are retained as saved.

## Scope and verification

SAE seeds are averaged within networks, not treated as additional network-training replicates. Intervals condition on fitted scores and baseline normalization. These results do not identify a natural-feature inventory, a causal effect of depth or a geometric mechanism, and do not validate Project1's separate binary detection or reconstruction-selection theorem.

The independent checker reproduces all 72 network-condition-k values and all 27 slope/interval fields within 2.14e-14, checks all 144 late-decline signs, and is retained with its machine-readable verification file. The three scripts pass standalone Ruff. On this publication branch based on main `39f96fc`, the full suite passed: 684 passed, 1 skipped, 8 subtests. Subsequent plot-label and task-scoped line-ending corrections passed the offline replay, independent checker and Ruff again; the full suite was not repeated for those presentation and portability changes.

For descriptive context only, PR #103 separately reports the same network grid at layer3.1. This task has no dependency on merging that PR and does not include or conduct a formal cross-stage comparison.
