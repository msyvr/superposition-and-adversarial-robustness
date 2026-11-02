# Week 2 A1 -- constructed-code diagnostics

**Completed:** exact perturbed-pentagon table, per-feature readouts, independent scalar replay and plot. Full derivations were provided separately for the team's weekly research notes; no TeX/PDF is included in this code task.

**Completed after sharing:** corrected B1 standard checkpoint, S=.9 restart1, using `dataset/s29_r01.npz` with its required SHA256 verified before execution. Both prescribed base-code tables are now present. No substituted training run or checkpoint was used. SAE results are Week 3 and are not included.

## Scientific result

- Uniform scaling by .5 changes FPD by .25 and raw interference by .0625, while fixed-energy interference and every nonzero column's cosine stay unchanged. The threshold-based stored count changes from 5 to 0 despite no zero columns.
- Restoring regular pentagon angles reaches the exact frame-potential lower bound. Fixed-energy interference changes from .37926961 to .375; risk decreases at all four tested noise levels.
- Dropping concept 1 decreases fixed-energy interference to .34904744 in this particular case, with the dropped target retained in the loss.
- **The proposed generic decrease after dropping is not universal.** The saved counterexample drops the weakest stored column but increases fixed-energy interference by 39.24%. The exact condition and counterexample below need a qualification of the table, not a forced favorable result.
- Risk is not monotonic here. Scaling down reduces the error at the two smallest noise levels, then raises it at the two larger levels. The exact identity R_(tW)(sigma)=R_W(sigma/t) explains the shift; noise may repair wrong midpoint decisions.

### Corrected trained toy (100 features in 20 dimensions)

| Change | FPD | Raw interference | Fixed-energy interference | Mean M on retained base-stored columns |
|---|---:|---:|---:|---:|
| Base |4.87238612|.03815742067|.04018237701|.45159109|
| Scale .5|1.21809653|.00238483879|.04018237701|.45159109|
| Rotation|4.87238612|.03814959621|.04017413731|.45161748|
| Drop concept 83|4.83204653|.03749607761|.04014797392|.45364281|

| Change | Risk at .05 | .1 | .2 | .4 |
|---|---:|---:|---:|---:|
| Base|10.17314|11.91880|17.17197|26.86960|
| Scale .5|11.91880|17.17197|26.86960|36.65220|
| Rotation|10.16935|11.91840|17.16958|26.86850|
| Drop concept 83|10.07580|11.81094|17.03580|26.67243|

These are expected sums of 100 presence-detection errors, estimated on 100000 common samples. Active amplitudes are Uniform[0,1] and presence probability .1. Noise is .05/.1/.2/.4 times the documented base code norm 1.6828432474005643. Per-row Monte Carlo SEs are .0121-.0134; they quantify sampling variation, not across-training variation. Rotation changes the errors only slightly; do not describe this as a substantial robustness gain or use marginal SEs as an unpaired significance test.

The norm-preserving rotation converged in eight L-BFGS-B iterations. Its frame potential 474.8029299896138 matches the universal lower bound 474.802929989614 to roundoff, providing a numerical lower-bound certificate for this instance (not an exact symbolic optimum proof). Base interference was already close to the minimum. The current norm-cutoff stored counts are 98/49/98/97; the scale-invariant mean M uses the unchanged base-stored identities, avoiding selection artifacts.

The independent verifier reproduced all 16 trained risks and their SEs exactly via the separate `data @ Gram` route; scalar readout discrepancies are at most 2.23e-16. This checks the implementation, not Bayes optimality of the chosen detector or generalization to all trained codes.

The pentagon uses independent Bernoulli p=.2, fixed before the run. The task itself does not fix p; this is a stated convention inherited from earlier notes, not a claim that the mentor registered it. The code uses binary presence detection with matched midpoint thresholds and common **absolute** noise across interventions. Risk is a sum of feature-error probabilities. These distinctions are specified in `PROTOCOL.md`.

### Drop qualification

Let E be total squared column norm, Q the **ordered** off-diagonal squared Gram sum, q the dropped column's squared norm, and A its squared-overlap sum with other columns. Removal gives E'=E−q and Q'=Q−2A. With the original n targets retained, the fixed-energy readout ratio is `(1−2A/Q) × [E/(E−q)]²`, when Q>0 and E−q>0. It decreases exactly when `2A/Q > 2q/E − (q/E)²`.

For columns (1,0), (1,0), (0,.6), the weakest stored column is the third. Dropping it leaves Q=2 unchanged but reduces E from2.36 to2, so fixed-energy interference increases from1875/3481 to.75 (+39.24%). The dropped target remains in the risk; its geometric cosine is undefined, not zero or silently discarded from the target count.

## Reproducibility and provenance

Run from the repository root. Every executable reads `[exact.week2_a1]` through `iuha.config.load()` in root `config.toml`; there is no separate settings file.

```powershell
uv run python scripts/exact/week2_a1/run.py --checkpoint '../dataset/s29_r01.npz'
uv run python scripts/exact/week2_a1/verify.py
uv run python scripts/exact/week2_a1/plot.py
uv run pytest tests/test_week2_a1.py -q
uv run ruff check scripts/exact/week2_a1 tests/test_week2_a1.py
```

Replace the checkpoint path with the actual local/shared path. `--out <directory>` is supported by all three executables. The default is ignored `results/week2_a1/`, containing full run dictionaries, source hashes, verification, tables and plots. Running without `--checkpoint` computes the pentagon only and explicitly marks the trained half unavailable; it does not regenerate the complete archived summary.

The committed `summary.json` removes all code-weight matrices. No NPZ, model weights, large arrays, TeX or PDF are included in this task folder. The committed CSVs, per-feature readouts and PNGs are small reproducible summaries. To refresh them after an intentional run, copy those small summaries from `results/week2_a1/`; keep `results.json` in ignored results storage.

- `PROTOCOL.md`: frozen question, data laws, intervention rules, stopping decision and explicit unresolved conventions, written before the calculation. Its future-tense checkpoint-access statement records the pre-run situation; access subsequently succeeded.
- `run.py`: primary calculation and SHA256 guard before the trained half.
- `verify.py`: independent scalar Gram, finite-state erfc and `data @ Gram` Monte Carlo replay. Does not import the producer. Reads full local `results.json`, verifies current producer/config/protocol hashes, and checks the current configuration matches the recorded settings.
- `plot.py`: draws saved results only; four fixed noise points, no additional sweep.
- `summary.json`, `verification.json`, `*_table.csv`, `*_features.csv`, `constructed_*.png`: completed small summaries.

Checkpoint provenance: corrected B1 standard arm, S=.9 restart1, source `toy-week2-b1` README and `standard_grid.json`, dataset `edaraumamaheswar/iuha-toy-checkpoints`, file `checkpoints/toy/standard/s29_r01.npz`. The required SHA256 is `65293342321babcf6baff0c31bf4c7eaf4083f56b80667ac2fd9a17b3ec6599e`. The checkpoint is loaded with `allow_pickle=False` and shape checked as 20 by 100. The code neither downloads nor trains a replacement.

The checkpoint's continuous active-amplitude data law differs from the binary pentagon. Its midpoint presence threshold and the constructed Bernoulli p remain explicitly stated implementation choices requiring mentor confirmation. The equal-norm pentagon reaches the analytic frame bound; the trained norm-preserving numerical solution reaches its bound to roundoff. Neither claim establishes universal robustness improvement.

## Decision

Both prescribed cases are complete. Stop here: no SAE run, wider model search or new arm comparison. The explicit implementation conventions and the proposed universal normalized-drop claim need mentor confirmation/qualification. Neither issue is concealed by the completed computation.
