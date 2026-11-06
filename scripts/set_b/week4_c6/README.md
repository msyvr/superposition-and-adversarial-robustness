# Week 4 C6: X4's architecture from Figure 8b

Which network does Bereska et al.'s "1×" in Figure 8b denote? From week 4's C6: if the authors have not said, compare
set (b)'s raw layer4.1 count ratio (ε = 0.03 over ε = 0, clean inputs) with the value their Figure 8b's 1× curve shows
at ε = 0.03. If their value lies within the range of set (b)'s three runs (a convention), their 1× is the standard
ResNet-18. The conclusion is recorded for week 6.

The rule applies: Bereska et al. have not said which network their 1× denotes.

## Result

| | Run 0 | Run 1 | Run 2 | Range |
| --- | --- | --- | --- | --- |
| Set (b) ratio, ε = 0.03 over the mean of the ε = 0 models, clean, raw | 5.4849 | 5.6746 | 6.2180 | 5.4849 to 6.2180 |

Figure 8b's 1× value at ε = 0.03: **2.7971**. Inside set (b)'s range: **no**.

**Conclusion (for week 6): Figure 8b's value lies outside the range of set (b)'s three runs, so the rule does not
identify their 1× as the standard ResNet-18.** The rule says what follows only when the value is inside the range, so
this records that it is not, without claiming more.

## All ratios

Each adversarially trained model's count divided by the mean count of the three ε = 0 models: the registered
normalization (`docs/prereg.md`, section 2; `decision.normalize`), since separately trained models are not paired by
seed. Mean over the three runs (standard deviation in brackets).

| Training ε | Input | Set (b) | Figure 8b, 1× | Difference |
| --- | --- | --- | --- | --- |
| 0.01 | clean | 3.3542 (0.1951) | 2.1308 | +57.4% |
| 0.01 | adversarial | 3.3306 (0.1671) | 2.1431 | +55.4% |
| 0.01 | model (average of the two) | 3.3424 (0.1804) | 2.1370 | +56.4% |
| 0.02 | clean | 4.9245 (0.4574) | 2.6684 | +84.6% |
| 0.02 | adversarial | 4.8593 (0.4028) | 2.6504 | +83.3% |
| 0.02 | model | 4.8918 (0.4296) | 2.6594 | +83.9% |
| 0.03 | clean | 5.7925 (0.3805) | 2.7971 | +107.1% |
| 0.03 | adversarial | 5.6999 (0.3916) | 2.7986 | +103.7% |
| 0.03 | model | 5.7461 (0.3860) | 2.7978 | +105.4% |

Set (b)'s ratios exceed Figure 8b's at every ε, and the gap grows with ε. Per-run values are in `c6_ratio.md`.

## Inputs

- **Set (b)'s counts:** C1's `count_raw.json` at layer4.1 (`clean_mean`, `adversarial_mean`, `count`) on Hugging Face
  (`algoverse-iua/week2-c1-checkpoints`, `week4_c1/t4_ref/<group>/eps_<ε>/run_<r>/layer4.1/`), measured by
  `scripts/set_b/week4_c1/c1_measure.py` on a Colab A100 (A100-SXM4-80GB) with TF32 off. ε = 0 is the T4 group (the
  registered ε = 0 models); each run is divided by the mean of the three ε = 0 models.
- **Figure 8b:** week 2 C4's reading of the 1× curve, `scripts/set_b/week2_c4/fig8b_1x_layer4_read_values.csv`.

## Files

| File | What it is |
| --- | --- |
| `c6_ratio.py` | reads C1's counts and the Figure 8b reading, computes the ratios, applies the rule |
| `c6_ratio.json` | every count and ratio, the comparison with Figure 8b, and the rule's verdict (`x4_verdict`) |
| `c6_ratio.md` | the rule, the verdict and the table |

## Running it

No GPU needed. From the repository root, with `HF_TOKEN` set:

```bash
uv run --with huggingface_hub python scripts/set_b/week4_c6/c6_ratio.py
```

Options: `--stage` (default layer4.1), `--condition` (default raw, the paper's own measure), `--reference`, `--fig8b`,
`--out`.