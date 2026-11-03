# Week 3, task B9: the toy outcomes

`outcomes.py` applies `decision.py` to B8's readouts of the three arms (`scripts/toy/week3_b8/readouts_{arm}.json`), with B7's inclusion and B2's superposition range. Each readout is averaged per restart over the superposition range less the sparsities the inclusion check excludes (`src/iuha/toy/outcomes.py`), and the arms are compared with Welch t intervals across the ten restarts (`docs/prereg.md`, "Weight measures in the toy" and "The count in the toy").

```
uv run python scripts/toy/week3_b9/outcomes.py
```

It refuses penalty readouts made with another `inclusion.json` than the committed one (B8 records its sha256). `--readouts`, `--inclusion`, `--p4` and `--out-dir` are for rechecks on other files. Tested in `tests/test_toy_outcomes.py` and `tests/test_toy_b9_script.py`, on constructed readouts whose outcome is known.

**The kept sparsities.** B7 excluded none, so all 26 sparsities of the superposition range are kept: indices 4 to 29, S = 0.2721 to 0.9.

## The weight measures: each is a scale artifact

Each measure is judged on its own, with its own reproduction test. Vulnerability is `attacked_over_clean` over the same arm's S = 0 model at the same restart; lower is more robust. Differences are estimates with 95 percent intervals.

| | FPD | Squared-dot interference |
| :-- | --: | --: |
| Reproduction: adversarial − standard | −0.4155 [−0.4217, −0.4092] | −0.004108 [−0.004185, −0.004032] |
| Vulnerability, adversarial − penalty | +0.01674 [+0.01590, +0.01757] | the same |
| Vulnerability, penalty − standard | −0.04222 [−0.04302, −0.04142] | the same |
| **Outcome** | **scale artifact** | **scale artifact** |

Both measures reproduce: adversarial training lowers each, with an interval below zero. The penalty arm, which has the adversarial arm's FPD by construction, is less vulnerable than the standard arm, and the adversarial arm is not less vulnerable than the penalty arm (its interval lies above zero). By the registered rule, matching the norm alone gives at least the gain adversarial training gives, for each measure.

**Fixed-energy interference, beside the stored count** (the same for both measures' files):

| | Fixed-energy interference | Stored count |
| :-- | --: | --: |
| Adversarial − penalty | −0.0001391 [−0.0002322, −0.0000461] | −0.7846 [−1.064, −0.5053] |
| Penalty − standard | −0.001027 [−0.001116, −0.000937] | |

## The count, against the stored count (no outcome)

The count has no published sign in the toy, so it is read against the stored count, adversarial minus standard:

| | Adversarial − standard |
| :-- | --: |
| Count, raw | −0.7232 [−1.207, −0.2397] |
| Count, global rescale | −0.7240 [−1.205, −0.2430] |
| Count, per-channel standardized | +0.01463 [+0.00005, +0.02921] |
| Stored count | −4.692 [−5.003, −4.381] |
| Fixed-energy interference | −0.001166 [−0.001259, −0.001073] |
| Δ (raw − rescaled count) | +0.000804 [−0.008635, +0.01024] |

The count falls with adversarial training, as the stored count does, but by much less, and from other sparsities (`figures/count_raw.png`, `figures/stored_count.png`). The count's difference comes from S = 0.33 to 0.43, where the adversarial count is 4 to 6 lower. The stored count's comes from S = 0.74 on, where the adversarial arm stores up to 12 fewer features, and there the count is about 40 in both arms, twice the hidden width (P3's saturation, week 2's B3). Δ's interval includes zero: the global rescale changes nothing here. Standardized, the count is about 40 at every kept sparsity in both arms (39.5 to 40.9 per model).

## Figures

`figures/{readout}.png`: each readout's mean over restarts against sparsity, by arm, with a band of one standard deviation and the superposition range shaded. The readouts are the stored count, FPD, both interferences, the worst-case cosine, the code's mean norm, attacked over clean error, vulnerability, and the count in each condition. Arms keep fixed colors and markers (standard, adversarial, penalty), and the numbers behind every figure are in B8's readouts files.

Described, not tested: the penalty arm's vulnerability is the lowest of the three at every one of the 26 kept sparsities. The adversarial arm's is slightly above the standard arm's from S = 0.47 to 0.72 (by at most 0.008) and below it from S = 0.74 on, by up to 0.077 at S = 0.9 (`figures/vulnerability.png`).

## Results and provenance

`outcome_fpd.json` and `outcome_interference.json` hold each measure's outcome with every interval; `outcome_count.json` holds the count's differences. Each holds the per-restart values it was computed from, the kept sparsities, the sha256 of every input file, and the commit: `ca2cbc8`, with no uncommitted changes.

The research doc's table for this outcome: at least one weight measure is a scale artifact, so the toy supports the explanation, and the real-network part tests how far it extends. No toy setting changes after these outcomes are posted.
