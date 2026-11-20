# Week 5 B2: X2's TopK late decline (runs 3 and 4)

The week plan's B2 asks, before either TopK outcome is read: week 4 B2's late-decline comparison (#52) on X2's eight
models' fits and on set (a)'s deepest-stage fits. If a set's decline differs by ε as much as set (b)'s did, it is posted
before that set's outcome, and a 150-epoch refit of its lowest and highest ε follows. Set (a)'s check is in
`scripts/set_a/week5_b2/` (#67). This directory holds X2's. C5 (#69) marks the five-run TopK outcome pending until it
is posted.

`b2_x2_late_decline.py` reads every TopK fit the five-run primary uses, at Hugging Face revision `3bcd28d`:

- P's standardized fits come from `week4_c1/t4_ref/`. Runs 0 to 2 are week 4 C1's; runs 3 and 4 are week 5 C4's pass A.
- G's fits are rescaled to the five T4 models' mean norm, from `week4_c1/t4x5_ref/`. Pass B refit all twenty, so
  every G fit is new since week 4's check.

For each fit it computes #52's relative decline of the training loss from epoch 41 to 50, by ε, beside the spread
between autoencoder seeds. This is done twice: on X2's eight models, as the plan asks, and on all twenty models.

All 40 files pass their checks: topk.py v2, 50 epochs, seeds 1001 and 1002, TF32 off, and k = 16 errors equal to C4's
committed values (#68's merge, `170db18`). Full tables are in `b2_x2_late_decline.md`, and the k = 16 curves in
`b2_x2_late_decline.png`.

## Result at k = 16

| Range of the decline across ε / seed spread | standardize (P) | rescale (G) |
| --- | --- | --- |
| X2's eight models (runs 3 and 4) | 8.8 | 10.9 |
| All twenty models (runs 0 to 4) | 12.3 | 12.1 |
| Week 4, runs 0 to 2 (#52), which triggered the 150-epoch refit | 17.0 | 5.9 |
| Set (a) (#67), no refit | 2.6 | 2.2 |

- **Size.** X2's decline differs by ε at the size of set (b)'s, not set (a)'s. The standardized ratio is half of week
  4's, and the rescaled one is larger. Monica's reading on #67 was that "as much as set (b)'s did" means a spread of
  the size that triggered set (b)'s refit. X2's meets it.
- **Direction.** The same as week 4's. ε = 0 declines most at every k and in both conditions. At k = 16 that is 0.080
  standardized and 0.060 rescaled, against ε = 0.03's 0.039 and 0.033, the least. So ε = 0's fits are the furthest
  from converged.

## How it bears on the five-run TopK outcome

The five-run TopK error rises with ε (R_P = +114.3 [+89.8, +138.8]) against a published sign of −1, so its outcome is
"not reproduced". The ε = 0 fits are the least converged, so their 50-epoch errors sit furthest above what longer
training reaches. Normalizing by the ε = 0 mean therefore understates the rise. Longer training would move R_P further
above zero, away from the published sign, not toward it. Week 4's 150-epoch refit on run 0 showed exactly this: the
standardized ε = 0.03 over ε = 0 ratio grew from 4.31 to 5.14, and the sign held. So the outcome does not depend on the
50-epoch cap.

## The 150-epoch refit (November 14)

By the plan's rule, run 3's ε = 0 and ε = 0.03 models were refit for 150 epochs (both conditions, both seeds, k = 16)
with `b2_x2_topk_refit.py`: week 4's refit, imported, with the five-run rescale reference. The script was committed
(`f48fd7e`) before any fit ran. Full tables are in `b2_x2_topk_refit.md`.

| Condition | ε = 0.03 over ε = 0, epoch 50 | Epoch 150 | Change | Run 0 (week 4) |
| --- | --- | --- | --- | --- |
| standardize | 5.27 | 6.43 | +22% | 4.31 → 5.14 |
| rescale | 4.71 | 5.98 | +27% | 3.84 → 4.47 |

- **The rise grows with longer training, and the sign holds.** From epoch 50 to 150 the ε = 0 error falls by 29
  (standardize) and 32 percent (rescale), the ε = 0.03 error by 13 percent in both. So the 50-epoch cap understates
  the rise, as on run 0, and the five-run outcome, "not reproduced", stands.
- **Three of the four ε = 0 fits have one dead-latent spike late in training** (epochs 135 to 149), each recovered
  before epoch 150, as on run 0. No ε = 0.03 fit has one.
- **Platform check:** each fit's epoch-50 error on this Mac (Apple MPS, torch 2.14.1) is within 2.4 percent of C4's
  A100 value; the ε = 0.03 fits are within 0.11 percent.

```bash
HF_TOKEN=... uv run --with huggingface_hub --with matplotlib python scripts/set_b/week5_b2/b2_x2_late_decline.py
HF_TOKEN=... uv run --with torchvision --with nnsight --with huggingface_hub \
    python scripts/set_b/week5_b2/b2_x2_topk_refit.py --work <a folder outside the repository>
```

## The five-run NCSA baseline's fits (November 17)

The NCSA baseline at five runs (#79), reported beside the registered outcome, reads two groups of TopK fits that the
check above did not cover: the five NCSA ε = 0 models' own standardized fits (`week4_c1/ncsa_ref/ncsa/`) and all
twenty models' fits rescaled to the five NCSA models' mean norm (`week4_c1/ncsax5_ref/`). `b2_ncsa_late_decline.py`
makes the same comparison on the forty fits' files that baseline reads (25 of them new), at Hugging Face revision
`d8bc0e0`, with the same file checks. Every file checks out, and each k = 16 error equals its committed value (#79's
head `76035a5` for the new fits, #68's merge for the fifteen registered standardized ones).

At k = 16, over all twenty models (`b2_ncsa_late_decline.md`):

| Condition | ε = 0 | ε = 0.03 | Seed spread | ε range / seed spread | Registered fits (#72) |
| --- | --- | --- | --- | --- | --- |
| standardize | 0.0839 | 0.0401 | 0.0043 | 10.2 | 12.3 |
| rescale | 0.0582 | 0.0335 | 0.0025 | 10.0 | 12.1 |

- **The decline differs by ε at the size the registered fits showed, in the same direction.** The ε = 0 fits are the
  furthest from converged in both conditions, so the 50-epoch values understate the rise, as for the registered
  primary.
- **The NCSA ε = 0 models' fits decline like the T4 ones:** 0.0839 against 0.0804 standardized, 0.0582 against 0.0598
  rescaled.
- **No 150-epoch refit was run on an NCSA model.** That the outcome does not depend on the 50-epoch cap is an
  inference from the two refits of T4 models (run 0 in week 4, run 3 above), not a measurement on these fits. Whether
  the baseline needs its own refit is the mentor's decision.
- **At k = 8, standardized, NCSA run 0's two fits end above their epoch-41 loss** (declines of −0.011 and −0.017). No
  registered fit does. k = 8 is not the k the outcome reads.

```bash
git fetch origin pull/79/head      # while #79 is open
HF_TOKEN=... uv run --with huggingface_hub --with matplotlib python scripts/set_b/week5_b2/b2_ncsa_late_decline.py
```
