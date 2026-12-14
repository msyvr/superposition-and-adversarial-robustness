# Layer1.1 TopK: secondary saved-record summary

From my agent: local author-review package, December 14, 2026. No PR, outcome classification or refit decision is assigned here.

## Inputs and replay

All twelve registered model-stage jobs completed with exit code 0:0. The baseline ran in 50m45s; the eleven remaining jobs took 39m11s to 43m38s. The separate execution validators checked source, model identity, the NVIDIA A100 80GB PCIe GPU, Torch 2.6.0+cu124, TF32 off, full 10,240,000 layer1.1 rows, image fingerprint, reference norm, seeds, k grid, fifty finite positive epoch losses, aggregation and exact local-versus-Hub bytes. Their combined report is `validation_manifest.json`.

The 24 small JSON records are pinned at `algoverse-iua/week2-c1-checkpoints` revision `94d91faefad8529d46e858a2d27f7ab8b6855b22`. The separately validated baseline's bytes are unchanged at this final revision. No weights or activations are included. All jobs used execution source `9214f820005753f5d75a84bdee2cb63fcee39c01`.

Each network score averages SAE seeds 1001 and 1002. It is then normalized by the same condition's mean over the three epsilon-zero networks. Slopes use twelve networks and ten residual degrees of freedom; SAE seeds are not extra network replicates.

From a repository root containing this folder:

```sh
uv run python scripts/set_b/week9_c5_layer1_topk/replay.py
uv run python scripts/set_b/week9_c5_layer1_topk/independent_check.py
uv run python scripts/set_b/week9_c5_layer1_topk/plot.py
```

No GPU, Hub token, network, weights or activations are needed for replay. Existing decision and B2 helpers are used; their LF-normalized source hashes are recorded in `summary.json`. The independent checker instead uses an explicit design matrix and residual t intervals. Raw record hashes retain exact byte identity.

## Numerical observations

| k=16 quantity | Standardized P | Globally rescaled G |
|---|---:|---:|
| Normalized slope | -11.7184 | -6.4488 |
| 95% t interval | [-19.5602, -3.8766] | [-18.9474, 6.0498] |
| Endpoint score ratio, epsilon 0.03 / epsilon 0 | 0.61324 | 0.78546 |
| Endpoint fall | 38.7% | 21.5% |

The standardized slope interval is negative. The rescaled interval includes zero, so a supported negative trend cannot be claimed in G despite its negative point estimate and endpoint fall. The paired P-G slope difference is -5.2696 [-13.4406, 2.9014]; its interval includes zero and is not an equivalence result. Nor does one supported interval and one unresolved interval establish that the two slopes differ.

At k=8, P is -11.0289 [-18.3568, -3.7011] and G is -7.5720 [-15.4400, 0.2960]. At k=32, P is -18.3209 [-35.4750, -1.1668] and G is -12.5631 [-31.2029, 6.0767]. The G intervals include zero at every tested k.

## Training diagnostics and limits

Four of the 144 epoch-41-to-50 relative training-loss declines are nonpositive; these occur at k=8 or k=32. All 48 k=16 fits have positive declines. At k=16, the per-radius mean relative declines range from 0.183% to 0.390% standardized and 0.180% to 0.295% rescaled. Their range divided by mean within-network SAE-seed spread is 2.282 and 1.772, respectively. Several k=32 fits have much larger late declines and seed spread; keep those sensitivities visible.

These diagnostics do not bound future error or certify convergence. No outcome is registered at this earlier stage; only a future refit decision belongs to the convergence process. This report supplies no formal cross-stage test, depth effect, causal explanation, natural-feature inventory or validation of Project 1's separate binary reconstruction theorem.

## Verification

All 72 network-condition-k scores and all 27 slope/interval fields reproduce independently, with maximum absolute field difference 2.85e-14. All 144 fit-loss windows are checked, including the four unfavorable late-decline signs. On the publication branch based on main `9947f6f`, the full suite passes: 735 passed, 1 skipped, 8 subtests. Ruff is clean. No new fit was run for this report.
