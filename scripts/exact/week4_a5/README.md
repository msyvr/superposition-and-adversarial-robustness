# Week 4 A5: agreement of the comparison statistic with the count

The 12 set (b) models at layer4.1 have Spearman ρ of 0.9860139860 for raw activations, 0.9860139860 after global rescaling, and 0.9790209790 after per-channel standardization. Each model contributes one point, using C1's clean/adversarial means after the SAE fits are averaged within each input type.

![Agreement by condition](agreement.png)

The horizontal axis is the comparison statistic, the vertical axis is the SAE effective count, and colors indicate training epsilon. The high pooled agreement describes model order across the full epsilon grid. Both measures separate the epsilon groups, so the pooled correlations provide limited evidence about seed ordering within a group. The two measures have different numerical scales.

Run `python scripts/exact/week4_a5/agreement.py` from the repository root with the project's Python environment. The script uses C1's committed table from #38 at 40c0d5f, verifies each complete 4-by-3 model grid and replays the per-model averaging and rank correlation. `agreement.json` retains the points, source hash and full-precision correlations.
