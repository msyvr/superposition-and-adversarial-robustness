# ReLU TopK: complete saved-record secondary summary

Label: `MONICA_TRACK`. The question is how the registered earlier-stage readout responds across training radius under its two conditions. Its connection to Project 1 is empirical readout coverage, rather than a proof or test of the reconstruction selection model. The smallest analysis uses 24 already saved records and stops after validation, numerical replay, independent arithmetic and plotting. No new fitting, outcome classification or automatic refit is included.

All 12 models, 24 condition records and 144 fits validate on the same NCSA A100 80GB PCIe / Torch 2.6.0+cu124 platform, with TF32 off, source `9214f82` and the namespace-only operational adapter `7ad6984`. Each fit uses all 10,240,000 rows, 50 epochs, seeds 1001/1002 and k = 8/16/32. Model, source, checkpoint and condition metadata, together with exact raw SHA pins, are retained in `validation_manifest.json`. Each model's immutable Hub revision is recorded because outputs arrived in distinct commits. The six Colab timing outputs are excluded.

At k = 16, the normalized slope is 301.8035 [168.4719, 435.1351] standardized and 200.2986 [119.0381, 281.5590] globally rescaled. The paired P minus G slope is 101.5049 [48.0404, 154.9695], using 95% t intervals with 10 df. Endpoint ratios are 9.7039 and 6.8627. These large normalized ratios sit on very small zero-model errors: 0.000202745 and 0.000222729 respectively. Endpoint absolute errors are 0.00196741 and 0.00152853. These are readout trends; they do not establish recovered-feature counts or a mechanism.

At k = 8, intervals include zero in both conditions. At k = 32, slopes are positive, but the records include near-zero reconstruction errors and many dead latents. Every result is retained in `summary.json`. No outcome rule is registered at these stages, and no outcome label is assigned.

Convergence remains for mentor interpretation: 6 of 144 late declines are nonpositive. At k = 16, the standardized zero-model mean late decline is 0.2084, but one fit declines by 0.8861, creating a large spread between seeds. The rescaled zero-model mean is -0.01947: loss rises in that window on average. Those finite-window training losses do not bound eventual held-out error or the trend after longer fitting. No automatic refit follows from this report.

Interpretation metadata: standardized zero models have 44, 40 and 47 constant channels out of 64; the epsilon = 0.03 models have 12, 21 and 9. Fixed k therefore has a different relative budget against nonconstant inputs across models. This does not establish a causal channel inventory. The baseline k = 32 fits have 469/472 dead latents out of 512 and errors near 3.6e-6. Metadata for these and all other models are in `interpretation_metadata.json`. These are existing fresh TopK transform/fit records, not new diagnostic fits or reattributed historical forward statistics.

Two arithmetic routes agree: the replay checks `decision.slope_interval` against `scipy.linregress`; separate OLS using normal equations on raw per-seed values, with residual t covariance, reproduces all nine slope/interval triples within 2.28e-13 (`independent_arithmetic.json`). The inherited B2 `late_decline` and `summarize` implementation is reused and hashed. SAE seeds are averaged within each network; 12 networks yield 10 residual df. Intervals condition on fitted scores and estimated zero-model normalization, and do not account for all fitting or platform uncertainty.

From the repository root, replay the saved records and independent arithmetic:

```sh
uv run python scripts/set_b/week10_relu_topk/replay.py
uv run python scripts/set_b/week10_relu_topk/independent_check.py
uv run python scripts/set_b/week10_relu_topk/plot.py
```

The reused diagnostic source path is `scripts/set_b/week5_b2/b2_x2_late_decline.py`. All source pins and exact record hashes are in `summary.json` and `validation_manifest.json`. `delivery_pins.json` records hashes of the report artifacts. The figure plots training radius against TopK error divided by the condition's zero-model mean; points average two SAE seeds within each network. Dashed lines are descriptive linear fits.

AI assistance was used for the replay, independent arithmetic, figure and write-up. Human author/mentor interpretation review is pending. This folder does not change registered scientific code, settings or outcome rules.
