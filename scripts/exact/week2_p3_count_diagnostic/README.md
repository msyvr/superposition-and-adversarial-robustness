# Why P3's effective count did not track stored features

**Week 2, Track A: explanatory follow-up to Track B's P3 validation.** This is separate from A1, the main adversarial-training comparisons, and optional X5. Mahesh supplied the corrected toy checkpoints and the original P3 results; Ashlesha supplied the shared count implementation. Indranil's follow-up retains the SAE dictionaries and examines what the count is measuring.

## Start here

P3 asked whether Bereska et al.'s SAE effective count tracks the known stored-column count in our toy setting. The required Spearman correlation was **0.9**. The measured correlation across **300 standard-arm toy models was 0.5505087962**, so P3 failed. The threshold, original result and prescribed interpretation are unchanged.

We investigated that failure using **seven selected checkpoints and two original SAE seeds each: 14 retained dictionaries**. The result is a concrete distinction:

> The SAE can reconstruct the hidden activations extremely well while learning a signed coordinate system rather than the original feature directions. Its effective count reflects how evenly those learned atoms are used, not the number of original stored columns.

The count-near-40 plateau corresponds to roughly 20 positive/negative direction pairs with balanced activity. Lower counts can occur with almost as many, or even more, active atoms when activity becomes concentrated. In the identified large dip, one mean-aligned atom carries about **21.4%** of activity; effective count falls to **29.3** despite **39–41 active atoms** and good reconstruction.

This is an explanation of the selected cases, not a new successful P3 validation, a claim that every SAE fails, or evidence that the main adversarial-training hypothesis has already been established.

## Why this check matters to the project

The dispute plan compares measurements used by studies reporting opposite responses to adversarial training. A measurement can be reproducible yet fail a proposed interpretation. P3 checks that interpretation in a toy where the original features are available.

Under the existing P3 rule, failure means **effective count is not validated as a stored-feature count at this toy size; its real-network results are read as reproduction only**. The planned effective-count experiments can still ask whether the published measurement's response reproduces and survives scale controls. They cannot automatically interpret that response as a change in the true number of concepts.

The TopK measurement, toy weight measurements, robustness readouts and registered decision rules have their own checks. This diagnostic does not replace them or change their predictions. We did not retune the SAE, change the 0.9 gate, or choose a replacement measurement to obtain a pass.

## Three different quantities

| Quantity | Definition here | What it does not establish |
|---|---|---|
| Stored source columns | Columns of the trained toy encoder W with norm at least 0.5 | An invariant concept count independent of this operational cutoff |
| Active SAE atoms | Learned atoms whose summed activation on the measurement inputs is nonzero | The original source-feature count |
| Effective count | Exponential entropy of each atom's share of total activation | The number of nonzero or original features |

For nonnegative atom activations, let A_j be atom j's total activity, p_j = A_j / sum(A), and N_eff = exp(-sum(p_j log p_j)). The source adds 1e-10 to the normalized shares and renormalizes before computing entropy; all our reproductions retain this convention.

Forty equally used atoms give a count near 40. If activity is concentrated in a few atoms, effective count falls even if all forty still fire. Consequently, effective count and active support are not interchangeable.

## What we ran, and what was selected after seeing results

1. Retained the two raw-SAE fits for the existing S=0.9, restart-1 checkpoint. Their geometry directly supported the signed-basis explanation.
2. Inspected five additional restart-1 checkpoints selected to cover the low-count region, plateau onset and irregular regions.
3. Found that restart 1 at index 7 was a plateau case, not one of the low-count runs responsible for the ten-restart dip. We explicitly recorded this selection gap.
4. Obtained the actual dipped checkpoint, **index 7, restart 6**, and inspected its two original fits. This addressed the missing case rather than substituting the plateau run for it.

Checkpoint selection was **post hoc, informed by the old P3 results**. This is explanatory analysis, not a preregistered prediction or an estimate of how often the mechanism occurs across all 300 models. The original protocols and the bounded analytical follow-up are included in this folder. Their original no-push instructions describe the investigation stage; publication of this diagnostic package was subsequently authorized. They are preserved as historical scope records.

Every checkpoint's bytes and embedded arm/index/sparsity/restart metadata were checked against the recorded SHA256. The checkpoint files are not uploaded here; they remain in the track's private [Kaggle dataset](https://www.kaggle.com/datasets/edaraumamaheswar/iuha-toy-checkpoints), access permitting. The fourteen retained SAE dictionaries are separate local diagnostic outputs, not the original toy checkpoints.

## Settings and provenance

- Toy: 100 source features, 20 hidden dimensions, standard-arm checkpoints from Mahesh's corrected B1 run; independent Bernoulli presence with probability 1-S and independent Uniform[0,1] active amplitudes; h = W x.
- SAE: unchanged `count.py` at commit `e3c3e63`, source path `src/iuha/measure/count.py`, SHA256 `92e7e69bda16e076607148562be555393457e9361d3c000a7cde428275f8f512`.
- Tied ReLU SAE, 200 atoms, no decoder bias; reconstruction MSE plus 0.1 times mean absolute latent activity. Adam 0.001, batch 128, up to 800 epochs, patience 50, deep-copied best state. Original seeds **1001 and 1002**; no hyperparameter search.
- Measurement inputs: first 10,000 examples of the original seeded 1024-row batch sequence. Within each batch, amplitudes are drawn before presence masks. The original input seed is **1,000,000 + checkpoint restart**; in particular restart 6 uses **1,000,006**, not restart 1's seed.
- Independent reconstruction set: 10,000 rows from the same checkpoint/input law, seed **2,000,000 + restart**. It diagnoses reconstruction under that distribution, not real-image generalization.
- Runtime: local Windows CPU, Torch 2.13.0, one Torch thread. Original P3 was macOS Torch 2.14.1. Counts differ slightly; these are not described as bit-identical original dictionaries.
- Source settings, checkpoint list and exact hashes are in root `config.toml`, under `[exact.week2_p3_count_diagnostic]`. The small summary identifies the original P3 data's generating commit and file hash.

## Results: all inspected cases

Counts below are the average of the two retained SAE fits. Ranges in active atoms are those two fits, not confidence intervals.

| Sparsity S | Toy restart | Stored columns | Effective count | Active atoms |
|---:|---:|---:|---:|---:|
| 0.000000 | 1 | 17 | 11.38 | 39 |
| 0.272105 | 1 | 28 | 26.79 | 43–50 |
| 0.327664 | 1 | 30 | 39.99 | 40 |
| 0.378983 | 1 | 35 | 38.37 | 57–69 |
| 0.426385 | 1 | 40 | 39.99 | 40 |
| 0.900000 | 1 | 98 | 39.99 | 40 |
| 0.426385 | 6 | 37 | 29.30 | 39–41 |

All inspected fits reconstruct well: held-out unexplained centered activation variance is approximately **0.0208%–0.1266%**. None of their stored source columns has maximum absolute cosine alignment at least 0.9 with an active SAE atom. That alignment threshold is a descriptive reference, not an additional registered pass/fail test.

![Selected checkpoint panel](panel_diagnostic.png)

The horizontal axis is **training sparsity**: a different toy checkpoint was trained at each selected value. These are not an evaluation-frequency sweep on one fixed model. Lines connect selected points and do not establish behavior between them. The six plotted cases are restart 1; the actual low-count restart 6 is shown below.

### The plateau: a reconstruction basis, not original-feature recovery

The plateau fits have 40 active atoms arranged in 20 almost opposite pairs; pair representatives are almost perpendicular. They reconstruct the 20-dimensional hidden vectors without closely recovering the original columns.

The relevant standard identity is simple. For an orthonormal basis q_1,...,q_m, use ReLU coefficients max(q_j^T h,0) and max(-q_j^T h,0), decoded along q_j and -q_j. Since max(a,0)-max(-a,0)=a, their decoded sum is h. Thus 2m signed coordinate atoms can reconstruct any m-dimensional vector. For m=20, that is 40 atoms, regardless of how many columns generated the vector.

This is a constructive explanation, **not** a theorem that the penalized optimizer must choose that basis. Actual fits have nonunit norms, nonzero biases and sometimes extra weakly active atoms. We inspect those actual fits rather than asserting that the ideal identity holds literally for every row.

### Low counts: activity concentration

At S=0, 39 atoms fire, but the largest carries about 52.2% of activity. Its direction almost coincides with the code's mean direction, and the mean accounts for about 93.61% of uncentered activation energy in the measurement sample. Centered covariance still has effective rank about 19.98.

At S=0.2721, the largest share is about 25.1%, with 43 or 50 active atoms but effective count only 26.79. At S=0.3790, 57 or 69 atoms fire but count is about 38.37. Neither low effective count is simply the disappearance of all but that many active atoms.

### The actual large dip: two checkpoints at the same sparsity

| Readout | Restart 1: plateau | Restart 6: dip |
|---|---:|---:|
| Stored source columns | 40 | 37 |
| SAE counts | 39.9931 / 39.9930 | 29.3191 / 29.2862 |
| Active atoms | 40 / 40 | 41 / 39 |
| Largest atom activity share | about 2.6% | about 21.4% |
| Exact mean-energy fraction | 0.012733% | 48.023568% |
| Exact centered covariance entropy rank | 19.99906 | 19.88017 |
| Held-out unexplained variance | about 0.021% | about 0.034% |

The dipped run's dominant atom aligns with its mean at absolute cosine 0.999889/0.999933. This supplies a direct explanation of the entropy-count decrease: much more activity is assigned to a mean-aligned atom, while roughly forty atoms still fire and reconstruction remains good. It does not demonstrate a loss of roughly eleven varying dimensions.

![Plateau versus actual dip](dip_comparison.png)

## Exact moments and the approximate Gaussian check

For the actual independent input law x_i = b_i U_i with presence probability p:

$$E[x_i]=p/2,\qquad \operatorname{Var}(x_i)=p/3-p^2/4.$$

For h = W x, this gives the exact identities

$$\mu_h=(p/2)W\mathbf 1,\qquad \Sigma_h=(p/3-p^2/4)WW^T.$$

They follow directly from independence and linearity. These are standard identities, not a claimed new theorem. Calculating them from the checkpoint confirms that the large mean contrast is not a finite-sample accident. Different checkpoints can have similar centered covariance but different W times the all-ones vector, hence different means.

A further **post-hoc reference**, with no coefficients fitted to the counts, assumes Gaussian hidden inputs and a signed orthonormal basis with one axis aligned to the mean. If Y is normal with mean nu and standard deviation s, its positive-part mean is

$$E[\max(Y,0)]=s\,\phi(\nu/s)+\nu\,\Phi(\nu/s).$$

This follows by integrating the normal density above zero. Apply it to the positive and negative mean-axis atoms and to the other zero-mean coordinates, normalize the resulting expected masses, and compute entropy. The full derivation is in `MATHEMATICS.md`.

The ideal Gaussian reference approximately reproduces the panel's low-count and near-40 regimes. With exact moments, it gives **39.9960** for the plateau checkpoint and **28.8482** for the dipped checkpoint, versus actual counts about 39.993 and 29.303. It is not exact: inputs are non-Gaussian, and learned dictionaries differ from the ideal basis.

We also apply the Gaussian moment formula to each actual learned encoder, including its bias and full projected covariance. This is not systematically more accurate. Gaussian tails give small activity to atoms that never fire on the actual bounded input sample, and some approximations exceed 40 slightly. Errors are preserved in `gaussian_reference_summary.json`; no parameter is fitted to remove them. These are explanatory approximations, not prospective P5/X5 predictions.

## Independent verification and limits

- The original local independent reviews regenerated inputs and checked retained dictionaries with separate NumPy calculations. The portable `verify.py` also checks NumPy forward calculations, geometry and exact moments, but explicitly reuses `diagnostic.py` for configuration, input generation and summary helpers. It is not a completely independent implementation of the whole pipeline. The original checked outcomes are retained; this distinction concerns verification scope.
- For the actual dipped fits, NumPy count differences from Torch are below 7.70e-8; held-out variance-fraction differences are below 2.50e-10. Small floating-point differences do not change the interpretation.
- The original 300-model correlation can be recomputed from `p3_validation_summary.csv` without any model weights or Torch.
- No mean-subtraction intervention was performed here. Mean alignment, activity mass and exact moment contrasts support the diagnosis; we do not claim an independently randomized causal effect of changing the mean alone.
- No global optimum is proved. No claim is made that all 300 dictionaries or real-network SAEs use the same mechanism.
- The original failure remains a failure. These results explain the mismatch in the examined regimes; they do not turn the main project hypothesis into a successful result.

## Files and how to review

1. Read this README first.
2. `summary.json` and `fit_summary.csv` hold all fourteen compact fit records, source provenance and checkpoint hashes. They contain no weights or activation arrays.
3. `p3_validation_summary.csv` preserves Mahesh's 300 model-level values used to recompute the failed correlation.
4. `diagnostic.py` reproduces the original selected raw fits with dictionaries retained; `verify.py` independently checks retained fits. Generated weights, inputs and full intermediate records stay under ignored `results/`.
5. `gaussian_reference_summary.json` and `MATHEMATICS.md` distinguish exact identities from approximation checks.
6. `INITIAL_PROTOCOL.md`, `PROTOCOL.md`, `FOLLOWUP_ANALYSIS_PROTOCOL.md` and `DIP_PROTOCOL.md` record the bounded scope and post-hoc status. The initial panel's missing dip was resolved by the subsequent dip protocol; it is not a current data request.

Nothing in this PR changes `count.py`, the P3 threshold, existing outcomes, the preregistration or another person's branch. It is a diagnostic report and reproducibility package for review. The original-source import/runtime integration issues are separate from the count failure examined here.

## Reproduction instructions

Run commands from the repository root. No weights are needed for the first three commands; the normal project environment is sufficient:

```powershell
uv sync --locked
uv run --locked python scripts/exact/week2_p3_count_diagnostic/validate_tables.py
uv run --locked python scripts/exact/week2_p3_count_diagnostic/diagnostic.py summary-check --summary scripts/exact/week2_p3_count_diagnostic/summary.json
uv run --locked python scripts/exact/week2_p3_count_diagnostic/plot.py
uv run --locked ruff check
uv run --locked pytest
```

`validate_tables.py` recomputes the 300-model raw Spearman correlation and cross-checks all fourteen committed fit records. It does not re-fit those models. `summary-check` checks internal consistency, not reconstruction from weights. `plot.py` recreates the panel and dip figures from committed summaries, including the compact top-ten activity-share data in `plot_data.json`. It writes figures under ignored `results/week2_p3_count_plots/`. Rendered pixels can vary with plotting-library/font versions; underlying plotted values are supplied.

**Full selected-fit reproduction needs seven private checkpoints** listed in `config.toml` and a CPU Torch environment. The original selected-fit records used Torch 2.13.0. Torch is now a main project dependency (`torch>=2.14.1`), so the redundant `p3-diagnostic` group is removed. Saved historical results are unchanged; a fresh scientific replay should record its actual Torch version. Keep downloads, caches, temporary files and generated outputs on the research drive. In the author's workspace, first dot-source `../enter_iuha.ps1` to route these to D:. Other machines should set equivalent workspace-local paths before installing packages.

The fitting function is loaded from its historical Git commit and checked against its recorded SHA256. If your clone lacks the historical object, fetch its source branch first. Do not replace it silently with another `count.py`:

```powershell
git fetch origin ashlesha/week2-c3
uv run --locked --group p3-diagnostic python scripts/exact/week2_p3_count_diagnostic/diagnostic.py fit --checkpoint-dir ../dataset --out results/p3_refit
uv run --locked --group p3-diagnostic python scripts/exact/week2_p3_count_diagnostic/verify.py --manifest results/p3_refit/manifest.json --checkpoint-dir ../dataset --out results/p3_refit_verified
```

The first command fits exactly the seven configured checkpoint cases with the original two SAE seeds. It writes per-case retained dictionaries, `diagnostic.json`, a relative-path `manifest.json` and an overall summary. A fresh fit has no automatically assigned original P3 fit comparison: `original_fit` is null, rather than invented. Differences from the archived numerical summaries must be reported, not tuned away. The second command performs no fitting: it replays those retained weights, compares with their producer's saved count/FVU, and checks the NumPy forward route and geometry. It does not by itself assert bitwise equality with the historical local fits.

If the original retained dictionaries are available privately, create a local manifest containing exactly the seven configured cases:

```json
{"cases": [{"index": 0, "restart": 1, "directory": "s00_r01"}]}
```

The one-entry snippet illustrates the schema only: include all seven entries. Each directory needs `diagnostic.json`, `sae_seed1001.npz` and `sae_seed1002.npz`. Relative paths are resolved beside the manifest. Pass that manifest to `verify.py` as above. Checkpoint bytes must match the hashes; no checkpoint substitutions are accepted. The original retained dictionaries are not in this Git upload, so replay of those exact fits requires that separate private artifact. This is a concrete reproducibility limit, not something the summary-only check resolves.

The optional geometry figure can also be regenerated when the index-29 retained dictionary is available:

```powershell
uv run --locked --group p3-diagnostic python scripts/exact/week2_p3_count_diagnostic/plot.py --dictionary-dir results/p3_refit/s29_r01 --checkpoint-dir ../dataset
```

That figure's cosine matrices, source alignment and reconstruction bars are recomputed from the supplied dictionary and regenerated inputs. New fits may produce different plots; do not substitute them silently for the archived retained-fit figure.

`replay_summary.json` supplies more detailed scalar checks, exact moments and Gaussian approximations; `verification.json` records the completed original-retained-fit portable replay: seven cases, fourteen fits, maximum count discrepancy 2.63e-7. That discrepancy is against the saved producer for the same dictionary, not against the original P3 SAE fit on another runtime. The fit/replay schema is covered by a base-environment regression test. Packaging this workflow did not require another scientific fitting sweep.

## Implication for the paper and requested review

Report the failed P3 gate and its existing fallback explicitly. The retained-dictionary analysis can explain why effective count is not a validated stored-feature counter in these cases. Continue the planned controls, naming their output accurately as *effective count*, without automatically translating it into a true concept number.

Please review the source/data provenance, the dictionary geometry and activity-balance interpretation, and the proposed scope of this explanatory result. This diagnostic is not a substitute implementation or a retroactive change to the registered hypothesis. The separate A2/A3 preregistration draft remains in PR #13.
