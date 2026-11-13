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

By the plan's rule, a 150-epoch refit of X2's lowest and highest ε (run 3's ε = 0 and ε = 0.03, both conditions, both
seeds, k = 16, as week 4's refit did for run 0) follows. Week 4's script `b2_topk_refit.py` takes about 13 minutes per
fit on Apple MPS, so about 2 hours for the eight fits.

```bash
HF_TOKEN=... uv run --with huggingface_hub --with matplotlib python scripts/set_b/week5_b2/b2_x2_late_decline.py
```
