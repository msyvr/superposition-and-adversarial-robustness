# Week 5 B2: set (a)'s TopK fits' late decline by ε

Week 5's B2 adds a check before set (a)'s TopK outcome is read (added November 8). Week 4 B2 (#52) found set (b)'s TopK
fits still falling at epoch 50, and by different amounts at different ε. This applies the same comparison to set (a)'s
deepest-stage fits (week 3 C6, #54), from their committed per-epoch losses. If set (a)'s decline differed by ε as much
as set (b)'s did, the plan asks for a post before set (a)'s outcome and a 150-epoch refit of ℓ2 ε = 0 and 5.

## Result

At k = 16, each fit's relative decline of its training loss from epoch 41 to epoch 50. Each ε's mean is over its two
autoencoder seeds (the seeds in brackets). The full table and every number are in `b2_set_a_late_decline.md` and `.json`.

| Condition | ℓ2 ε = 0 | ℓ2 ε = 1 | ℓ2 ε = 3 | ℓ2 ε = 5 | Seed spread | ε range / seed spread | Set (b)'s, k = 16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| standardize | 0.0239 [0.0244, 0.0234] | 0.0243 [0.0245, 0.0242] | 0.0255 [0.0253, 0.0257] | 0.0253 [0.0258, 0.0249] | 0.0006 (0.0009) | 2.6 | 17.0 |
| rescale | 0.0251 [0.0255, 0.0247] | 0.0257 [0.0257, 0.0258] | 0.0259 [0.0259, 0.0259] | 0.0261 [0.0256, 0.0266] | 0.0005 (0.0010) | 2.2 | 5.9 |

| Condition | Set (a), ℓ2 ε = 0 − 5 | Set (b), ε = 0 − 0.03 | Set (a) fits falling every epoch |
| --- | --- | --- | --- |
| standardize | -0.0015 | +0.0399 | 8 of 8 |
| rescale | -0.0010 | +0.0244 | 8 of 8 |

- **Set (a)'s decline does not differ by ε as much as set (b)'s did.** Across ε it spans 2.6 (standardize) and 2.2
  (rescale) times the seed spread, against set (b)'s 17.0 and 5.9. So no 150-epoch refit follows, and set (a)'s TopK
  outcome can be read.
- **Every set (a) fit is still falling, at about the same rate at every ε.** Each of the 16 fits' loss falls at every
  epoch from 41 to 50, by 2.3 to 2.7 percent in all (`b2_set_a_late_decline.png`). The interim results noted that this
  decline is larger than set (a)'s ε = 0 to 5 difference in TopK error. Since it is nearly the same at every ε, further
  training would lower all four models' errors alike. What it would change between them is the difference in decline.
- **That difference is small and points the other way from set (b)'s.** In set (b) the ε = 0 fits fell about twice as
  far as the ε = 0.03 fits, a gap of +0.0399 (standardize). In set (a), the ℓ2 ε = 0 fits fall slightly *less* than
  the ℓ2 ε = 5 fits: −0.0015 standardize and −0.0010 rescale. If anything, longer training would widen set (a)'s small
  fall in TopK error with ε, not remove it.
- Each set (a) mean is over two fits, against six in set (b) (three runs, two seeds). Means of fewer fits spread more
  by chance alone, so the set (a) ratio is if anything an overstatement next to set (b)'s.

**Reading for the reviewer.**
- "As much as set (b)'s did" (week 5's B2) is taken as a ratio at or above set (b)'s, per condition, at k = 16, the TopK
  error the primary reads. Week 4's wording for set (b) was looser: post if the decline differs by ε "by about the
  spread between seeds or more". Set (a)'s ratios, 2.6 and 2.2, would meet that one. So this result is posted before
  set (a)'s outcome either way. Only the refit depends on the reading.
- Set (a)'s committed losses are for k = 16 only (week 3 C6's `export_fits.py` copies only those), so k = 8 and 32 are
  not compared.
- The fits are matched to the per-seed file by ε, condition and seed, and their rule epochs must agree. The rule epoch
  is 12 or 13 for every fit, though, so that match would not catch two ε labels swapped in the epochs file. A swap
  would leave the ratios and the verdict unchanged, but not the sign of the lowest-minus-highest gap.

## Method

- **Quantity.** #52's, unchanged: `(loss at epoch 41 − loss at epoch 50) / loss at epoch 41`, where the loss is
  `topk.py`'s `epoch_losses` (each epoch's mean reconstruction MSE over the rows' variance, in training). The seed spread
  is, per model, |decline at seed 1001 − decline at seed 1002|, averaged over the four models. The ε range is the
  largest ε mean minus the smallest.
- **Inputs, read with `git show` at pinned commits** (no download, no refit):
  - `scripts/set_a/week3_c6/set_a_c6_resnet50_topk_k16_epochs.json` and `set_a_c6_resnet50_per_seed.csv` at #54's merge
    (`6f11488`);
  - `scripts/set_b/week4_b2/b2_topk_late_decline.json` at #52's merge (`6c20383`), for set (b)'s ratios and gaps.
  Each file's SHA-256 is in the JSON.
- **Checks.** Every fit ran all 50 epochs and has 50 finite, positive losses. Both seeds are present for every model
  and condition. The per-seed file has exactly one k = 16 row per fit, each with 50 epochs run and the fit's 1 percent
  rule epoch. Set (b)'s result records no problems and used the same epochs, 41 to 50. The script exits 1 and computes
  no verdict if any check fails. `tests/test_b2_set_a_late_decline.py` also checks that the decline is computed exactly
  as #52's script computes it, and that a rerun reproduces the committed JSON.

## Files

| File | What it is |
| --- | --- |
| `b2_set_a_late_decline.py` | reads the committed files, checks them, and writes the three files below |
| `b2_set_a_late_decline.json` | every decline by ε, condition and seed; the seed spreads; set (b)'s ratios and gaps; the inputs' SHA-256s |
| `b2_set_a_late_decline.md` | the two tables above |
| `b2_set_a_late_decline.png` | each k = 16 fit's loss relative to its epoch-50 value, from epoch 21 |

## Running it

From the repository root (no GPU, no token, a few seconds):

```bash
uv run python scripts/set_a/week5_b2/b2_set_a_late_decline.py
```

Tests: `uv run pytest tests/test_b2_set_a_late_decline.py`.
