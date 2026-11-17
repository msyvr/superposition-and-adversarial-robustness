# Week 5 C5: the primary at five runs

decision.py on set (b) at layer4.1 with all twenty models (training ε = 0, 0.01, 0.02, 0.03; runs 0–4, training
seeds 42–46): the count (raw against global rescale) and the TopK error at k = 16 (standardized against global
rescale), as preregistered (section 5, "Primary"). This is the registered result; week 4 C4's three-run computation
is reported beside it.

**Status: B2 confirmed** (week 5 B2, #73, against #69's merge `f989fe8`): `b2_recheck.py` passes 21 of 21 checks,
largest relative difference 7.9e-16. Week 5 B2's convergence check on runs 3–4 is posted too (#72), so TopK's outcome
no longer carries a pending mark.

## Result

Slopes on ε of each condition's values, normalized by the mean of the five ε = 0 models; 95% t intervals, 18 degrees
of freedom (20 models). Δ is the slope of the per-model difference P − G.

| Runs | Measure | R_P | R_G | Δ | Norm ratio, clean (adversarial) | Outcome | Share Δ/R_P |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **5 (registered)** | count | +163.270 [+143.690, +182.850] | +147.834 [+130.489, +165.178] | +15.436 [+12.572, +18.300] | 1.2656 (1.2434) | **remains** | 0.095 |
| 3 (week 4 C4) | count | +157.876 [+129.722, +186.030] | +142.796 [+118.026, +167.565] | +15.080 [+11.076, +19.085] | 1.2508 (1.2291) | remains | 0.096 |
| **5 (registered)** | TopK error, k = 16 | +114.311 [+89.790, +138.832] | +97.074 [+72.027, +122.121] | +17.237 [+13.846, +20.629] | 1.2656 | **not reproduced** | |
| 3 (week 4 C4) | TopK error, k = 16 | +108.959 [+73.646, +144.272] | +92.514 [+56.444, +128.585] | +16.444 [+11.360, +21.528] | 1.2508 | not reproduced | |

- **count:** R_P and R_G both lie above zero: the published sign (+1) is reproduced and the rise remains under the
  global rescale. The share Δ / R_P = 0.095.
- **TopK error:** the published sign is −1; R_P lies above zero, so it is not reproduced. 
- **TopK convergence** (week 5 B2, #72, `scripts/set_b/week5_b2/README.md`; runs 0–2 in week 4 B2, #52): over all
  twenty models the decline over epochs 41–50 differs by ε 12.3 times the mean seed spread standardized and 12.1
  times rescaled (runs 3–4 alone: 8.8 and 10.9), the size that triggered week 4's refit. The direction is week 4's:
  ε = 0 declines most, so its fits are the furthest from converged and normalizing by their mean understates the
  rise. A 150-epoch refit of run 3's ε = 0 and ε = 0.03 models keeps the sign and grows the rise (the ε = 0.03 over
  ε = 0 error ratio goes from 5.27 to 6.43 standardized and from 4.71 to 5.98 rescaled), as week 4's refit of run 0
  did (4.31 to 5.14, 3.84 to 4.47): the ε = 0 error falls 29 and 32 percent from epoch 50 to 150, the ε = 0.03 error
  13 percent. Three of the four ε = 0 refits have one dead-latent spike between epochs 135 and 149, each recovered
  before epoch 150; the refit ran on Apple MPS, with each epoch-50 error within 2.4 percent of the A100 value
  (`scripts/set_b/week5_b2/b2_x2_topk_refit.md`). The outcome does not depend on the 50-epoch cap.
- **Against three runs:** the outcomes and shares are unchanged, and the estimates move little (count R_P +3.4
  percent, TopK R_P +4.9 percent). The intervals are about 30 percent narrower (count R_P half-width 19.58 against
  28.15; Δ 2.86 against 4.00).
- **Norm ratios** (section 3): the mean activation norm of the five ε = 0.03 models over the five ε = 0 models,
  1.2656 on clean inputs and 1.2434 on adversarial inputs (the count reads both; TopK clean inputs only).

`c4_slopes_t4x5_ref.png` plots both measures' normalized values against ε with both fitted slopes.

## Inputs

- **Models:** T4 ε = 0 (`week2_c1/…`, runs 0–2 from week 2 C1, runs 3–4 from week 5 C0) and ε = 0.01, 0.02, 0.03
  (`set_b/…`, runs 0–2 from week 3 C2, runs 3–4 from X2).
- **Per-model values:** week 5 C4's (`scripts/set_b/week5_c4/`):
  - P (raw count, standardized TopK error) from `week4_c1/t4_ref/` on Hugging Face, which holds runs 0–4; neither
    depends on the reference;
  - G (rescaled count and TopK error) from `week4_c1/t4x5_ref/`, the global rescale to the mean norm of the five T4
    ε = 0 models (the mentor, November 10: at five runs the reference, and the normalization, use the set's five
    ε = 0 models).
- **Platform:** every value measured on a Colab A100-SXM4-80GB, torch 2.11.0+cu130, TF32 off.

## Rechecking it (B2)

All of decision.py's inputs are in `c4_values_t4x5_ref.csv`. From a clean checkout:

```python
import csv
from iuha import decision
rows = list(csv.DictReader(open("scripts/set_b/week5_c5/c4_values_t4x5_ref.csv", encoding="utf-8")))
for measure in ("count", "topk"):
    r = [x for x in rows if x["measure"] == measure]
    res = decision.activation_outcome([float(x["p_value"]) for x in r], [float(x["g_value"]) for x in r],
                                      [float(x["epsilon"]) for x in r], decision.PUBLISHED_SIGN[measure],
                                      [float(x["clean_mean_norm"]) for x in r])
    print(measure, res.outcome, res.r_p, res.r_g, res.delta, res.norm_ratio, res.share)
```

Compare with `c4_primary_t4x5_ref.json`.

## Files

| File | What it is |
| --- | --- |
| `c4_values_t4x5_ref.csv` | every model's P and G values per measure (raw and normalized), clean mean norm, and the count's adversarial mean norm |
| `c4_primary_t4x5_ref.json` | R_P, R_G, Δ (estimate, interval, df), norm ratios, outcome, share, and where P and G come from |
| `c4_primary_t4x5_ref.md` | the same, as a table |
| `c4_slopes_t4x5_ref.png` | normalized P and G against ε, with both slopes, per measure |

## Running it

No GPU. From the repository root, with `HF_TOKEN` set:

```bash
uv run --with huggingface_hub --with matplotlib --with scipy python scripts/set_b/week4_c4/c4_primary.py \
    --five-run --topk-convergence-posted --b2-confirmed f989fe8
```

The five-run NCSA baseline: add `--reference ncsa` (writes `*_ncsax5_ref.*`). On Windows, prefix `PYTHONUTF8=1` when
redirecting the output to a file.