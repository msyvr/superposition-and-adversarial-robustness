# Week 4 C4: the primary at three runs

decision.py on set (b) at the deepest stage (layer4.1), per the preregistration (section 5, "Primary"): the count
(raw against global rescale) and the TopK error at k = 16 (standardized against global rescale), one test per measure,
with no correction across the two. The ε = 0 baseline is the three T4 models (the registered outcome). The same
computation with A7's three NCSA ε = 0 models as the baseline is reported beside it once those models are measured.

**Status: to be posted once B2 confirms.** B2 reruns decision.py from the committed per-model values below and
confirms every number in `c4_primary_t4_ref.json`; the primary enters the paper only once the two agree. The
registered result is the five-run one (week 9, X2) if X2 completes; this is the three-run computation.

## Result (T4 baseline)

Slopes on ε of each condition's values, normalized by its own ε = 0 mean; 95% t intervals, 10 degrees of freedom
(12 models). Δ is the slope of the per-model difference P − G.

| Measure | P | G | R_P | R_G | Δ | Norm ratio, clean (adversarial) | Outcome | Share Δ/R_P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | raw | rescale | +157.876 [+129.722, +186.030] | +142.796 [+118.026, +167.565] | +15.080 [+11.076, +19.085] | 1.2508 (1.2291) | **remains** | 0.096 |
| TopK error, k = 16 | standardize | rescale | +108.959 [+73.646, +144.272] | +92.514 [+56.444, +128.585] | +16.444 [+11.360, +21.528] | 1.2508 | **not reproduced** (pending: B2's convergence check) | |

- **count:** R_P lies above zero (the published sign, +1, is reproduced) and R_G lies above zero too, so the rise
  remains under the global rescale. The share Δ / R_P = 0.096.
- **TopK error:** the published sign is −1 (the error falls with ε); R_P lies above zero, so the published sign is not
  reproduced. **Pending** until B2's convergence check is posted (week 4 B2): every fit ran 50 epochs, and the late
  decline of the per-epoch loss looks different at ε = 0 and ε > 0, which is the case B2 checks first. Rerun with
  `--topk-convergence-posted` to drop the mark once it is posted.
- **Norm ratios** (section 3): the mean activation norm of the ε = 0.03 models over the ε = 0 models, 1.2508 on clean
  inputs and 1.2291 on adversarial inputs. The adversarial ratio applies to the count, which reads both input types;
  TopK reads clean inputs only.

`c4_slopes_t4_ref.png` plots both measures' normalized values against ε, with both fitted slopes.

## Rechecking it (B2)

Every input is committed in `c4_values_t4_ref.csv`: per measure and model, ε, the P and G values (raw and
normalized), the clean mean activation norm and, for the count, the adversarial mean activation norm. From a clean checkout:

```python
import csv
from iuha import decision
rows = list(csv.DictReader(open("scripts/set_b/week4_c4/c4_values_t4_ref.csv", encoding="utf-8")))
for measure in ("count", "topk"):
    r = [x for x in rows if x["measure"] == measure]
    res = decision.activation_outcome([float(x["p_value"]) for x in r], [float(x["g_value"]) for x in r],
                                      [float(x["epsilon"]) for x in r], decision.PUBLISHED_SIGN[measure],
                                      [float(x["clean_mean_norm"]) for x in r])
    print(measure, res.outcome, res.r_p, res.r_g, res.delta, res.norm_ratio, res.share)
```

Compare with `c4_primary_t4_ref.json` (`measures.count`, `measures.topk`). The per-model values come from C1:
`scripts/set_b/week4_c1/c1_values_t4_ref.csv` (count, TopK) and `c1_rescale_t4_ref.json` (the rescale's inputs).

## Inputs

- **Models:** set (b)'s twelve CIFAR-10 ResNet-18s: T4 ε = 0 (`week2_c1/…`) and ε = 0.01, 0.02, 0.03
  (`set_b/…`), three runs each, training seeds 42–44.
- **Per-model values:** C1's (`scripts/set_b/week4_c1/c1_measure.py`; Hugging Face `week4_c1/t4_ref/…`):
  - the count is the mean of the model's clean-input and adversarial-input means (four fits);
  - the TopK error is the clean-input error at k = 16, the mean of seeds 1001 and 1002 (`topk.py` v2, all 50 epochs);
  - the global rescale brings each model to the T4 trio's mean norm, separately for clean and adversarial inputs.
- **Norm ratio:** the clean mean activation norm of the ε = 0.03 models over the ε = 0 models (1.2508, as C3).
- **Platform:** every value measured on a Colab A100-SXM4-80GB, torch 2.11.0+cu130, TF32 off.

## Files

| File | What it is |
| --- | --- |
| `c4_primary.py` | reads C1's values from Hugging Face, applies decision.py, writes the files below; `--reference ncsa` for A7, `--stage` for C5 |
| `c4_values_t4_ref.csv` | every model's P and G values per measure (raw and normalized), clean mean norm, and the count's adversarial mean norm: decision.py's inputs |
| `c4_primary_t4_ref.json` | R_P, R_G, Δ (estimate, interval, df), norm ratios (clean; the count's adversarial), outcome, share, and TopK's pending mark |
| `c4_primary_t4_ref.md` | the same, as a table |
| `c4_slopes_t4_ref.png` | normalized P and G against ε, with both slopes, per measure |

## Running it

No GPU. From the repository root, with `HF_TOKEN` set:

```bash
uv run --with huggingface_hub --with matplotlib --with scipy python scripts/set_b/week4_c4/c4_primary.py
```

A7's baseline, once the NCSA controls are measured in C1: add `--reference ncsa` (writes `*_ncsa_ref.*`). On Windows,
prefix `PYTHONUTF8=1` when redirecting the output to a file.
