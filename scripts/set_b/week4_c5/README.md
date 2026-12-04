# Week 4 C5: other stages (secondary)

C1's and C4's computation repeated at relu, layer1.1, layer2.1 and layer3.1, as secondary results: for each of set
(b)'s twelve models, the count and the comparison statistic in three conditions (raw, global rescale to the T4
models, standardize), then decision.py on the count (raw against global rescale) at each stage.

**Still to come:** the TopK error at k = 16 (standardized against global rescale) at each stage. A7's NCSA baseline is not part of C5.

The mentor's November 9 review of PR #41 requires these earlier-stage count results to be reported without directional outcome labels. The count's published rise was registered only at the deepest stage. The slopes and intervals below are descriptive secondary summaries, not registered reproduction or scale-artifact outcomes. The deepest-stage primary and TopK's existing contract are unchanged.

## decision.py on the count, each stage

Slopes on ε of each condition's values normalized by its own ε = 0 mean; 95% t intervals, 10 degrees of freedom.
Δ is the slope of the per-model difference, raw minus rescale.

| Stage | R_P (raw) | R_G (rescale) | Δ | Norm ratio |
| --- | --- | --- | --- | --- |
| relu | +15.553 [+11.016, +20.090] | +8.734 [+4.886, +12.582] | +6.819 [+4.896, +8.742] | 1.6713 |
| layer1.1 | −1.420 [−5.454, +2.613] | −3.835 [−9.235, +1.565] | +2.415 [+0.248, +4.581] | 1.7619 |
| layer2.1 | +0.217 [−1.062, +1.496] | −0.793 [−2.429, +0.842] | +1.011 [+0.385, +1.636] | 1.5586 |
| layer3.1 | +2.017 [+1.074, +2.961] | +3.365 [+2.010, +4.719] | −1.347 [−1.975, −0.720] | 1.9920 |

For comparison, C1/C4's stage, layer4.1, is in `scripts/set_b/week4_c4/`. At layer3.1 the rescaled count rises faster
than the raw one (Δ below zero). This does not identify the cause of the difference.

`relabel_secondary.py` reproduces the four intervals from their saved per-model CSVs, verifies them against the pinned historical computation, and rewrites only the secondary interpretation fields, reports and plot titles. It needs no Hub token, images, model weights or fits:

```sh
uv run python scripts/set_b/week4_c5/relabel_secondary.py
```

Every model's values: `c5_values_t4_ref.md` / `.csv` (all four stages) and `c5_values_<stage>_t4_ref.csv` (the values
decision.py read, raw and normalized, with each model's clean mean norm).

## Platform

Every model was measured with `scripts/set_b/week4_c1/c1_measure.py` on a Colab A100 with TF32 off. After a Colab
disconnect, the three ε = 0.03 models' results at these four stages (81 files) were measured on an
NVIDIA A100-SXM4-40GB; everything else, including all of layer4.1, on an NVIDIA A100-SXM4-80GB. Same A100 chip, same
code, seeds and images. The mentor confirmed this needs no rerun. Every result file records its GPU.

## Files

| File | What it is |
| --- | --- |
| `c5_stages.py` | runs C1's table and C4's computation at the four stages |
| `c5_values_t4_ref.csv` / `.md` | every model's count and comparison statistic, each stage and condition |
| `c5_primary_<stage>_t4_ref.json` / `.md` | decision.py's intervals, norm ratio and outcome at that stage |
| `c5_values_<stage>_t4_ref.csv` | the per-model values decision.py read at that stage |
| `c5_slopes_<stage>_t4_ref.png` | the normalized raw and rescaled counts against ε, with both slopes |

## Running it

No GPU. From the repository root, with `HF_TOKEN` set, on a branch with `c1_measure.py` and `c4_primary.py`:

```bash
uv run --with huggingface_hub --with matplotlib --with scipy python scripts/set_b/week4_c5/c5_stages.py
```

The per-model results it reads are on Hugging Face (`algoverse-iua/week2-c1-checkpoints`,
`week4_c1/t4_ref/<group>/eps_<ε>/run_<r>/<stage>/`). Options: `--stages` (some of the four), `--reference`.
