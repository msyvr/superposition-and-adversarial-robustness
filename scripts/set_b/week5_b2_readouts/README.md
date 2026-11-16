# Week 5 B2: sets (a) and (b)'s robustness readouts, rechecked

The week plan's B2 asks for set (b)'s and set (a)'s robustness readouts "recomputed from committed files". The
readouts are accuracies measured on a GPU, so the committed files cannot reproduce a model's accuracy. What they can
confirm is that every reported number is the one measured and that the files agree with each other and with the
earlier tasks they cite. `b2_readouts_recheck.py` checks that, for:

- **set (b):** week 5 C1's accuracy under Gaussian noise (`scripts/set_b/week5_c1/`, on main at `7d20359`), beside
  week 4 C2's PGD-20 accuracy;
- **set (a):** week 5 C3's noise and PGD-20 accuracy (`scripts/set_a/week5_c3/`, PR #71 at `71d2a62`), beside week 3
  C6's top-1 accuracy.

## Result

All 23 checks pass (`b2_readouts_recheck.md`).

- Each CSV holds its JSON's per-model numbers, and the `.md` and README tables print them.
- Set (b)'s means over the three runs, recomputed here, are the ones the `.md` and the README print, at every ε.
- Every accuracy is a whole number of images out of 10,000.
- Each noise norm is σ times the set's mean input norm (29.0994 for set (b), 195.8176 for set (a)).
- Clean accuracy equals the earlier task's for every model: week 4 C2's for set (b)'s twelve, week 3 C6's top-1 for
  set (a)'s four. Set (b)'s PGD-20 column is week 4 C2's value for each model.
- Set (a)'s PGD step (0.625) is 2.5 ε / 20 steps at ε = 5, as its README states.

**Not checked here:** the accuracies themselves. Confirming them needs a second GPU run of each script.

## Running it

```bash
git fetch origin pull/71/head
uv run python scripts/set_b/week5_b2_readouts/b2_readouts_recheck.py
```

No GPU, no network. Tests: `tests/test_b2_readouts_recheck.py` (9).
