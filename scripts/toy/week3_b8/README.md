# Week 3, task B8: every readout on every model

`readouts.py` reads every model of the three arms, 300 each, and writes one file per arm, `readouts_{arm}.json`.

```
uv run python scripts/toy/week3_b8/readouts.py [--arms standard adversarial penalty]
```

**Readouts**, per model (`src/iuha/toy/full_readouts.py`):

- week 2's (B1's `standard_grid.json` lists them): the stored count, FPD, squared-dot and fixed-energy interference, the worst-case cosine as its mean over stored features, and the hidden code's mean norm and per-unit standard deviations;
- the clean and attacked reconstruction error, with Section 3.1.3's attack at 0.1 of the batch's mean input norm, and their ratio, `attacked_over_clean`;
- vulnerability: `attacked_over_clean` divided by the same arm's S = 0 model at the same restart, so it is 1 at S = 0 in every arm;
- the count from count.py's 200-atom autoencoder on 10,000 codes, in the three conditions (raw, globally rescaled, per-channel standardized), each the mean over seeds 1001 and 1002, with each fit in `count_fits`. The global rescale's reference is the standard arm's mean code norm at the model's sparsity (B1's `code_mean_norm_mean`), as P3 used.

A's detection error is A2's, computed on the same checkpoints, not here.

**The standard arm's counts are P3's** (`scripts/toy/week2_b3/p3.json`: the same codes, seeds and settings), attached after checking each model's file is the one B1 recorded; its rows say `count.py 2026-10-24 v1`, the version P3 ran. The adversarial and penalty arms' counts are fitted here with v2, which changes no step of the fit: `scripts/toy/week2_b3/README.md` records v2 reproducing 18 of P3's counts exactly.

**The penalty arm waits for B7.** The script refuses to read it until `scripts/toy/week3_b7/inclusion.json` exists and is committed, so the kept and excluded sparsities are posted before any readout but FPD is computed on a penalty model, and `readouts_penalty.json` records that file's sha256 (B9 checks it).

Each model's record is saved under `states/toy/b8/{arm}/` (never committed) as it finishes, so an interrupted run resumes; a saved record made from another weight file, coefficient, or settings is refused. `--steps`, `--restarts`, `--grid-points` and `--max-epochs` are for quick checks of the script, which need their own `--checkpoints`, `--states`, `--inclusion` and `--out-dir`. Tested in `tests/test_toy_full_readouts.py` and `tests/test_toy_b8_script.py`.

**This run.** Each file records the commit it ran from, all with no uncommitted changes:

| Arm | Commit | Count |
| :-- | :-- | :-- |
| standard | `0281c45` | P3's, attached |
| adversarial | `1d87a39` | fitted here, 2 processes beside B6 |
| penalty | `d360dc4` | fitted here, after B7's inclusion was committed and posted |

The two commits differ only in the standard arm's rows: at `1d87a39` they left `count_version` and `reference_norm` blank, and at `0281c45` they carry P3's count.py version and B1's reference norm. Both read the code version once, before any results file is written, so a later arm's record does not count an earlier arm's file as an uncommitted change.
