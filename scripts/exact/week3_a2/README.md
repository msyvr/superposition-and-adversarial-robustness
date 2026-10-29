# Week 3 A2: matched-detector robustness readouts

## Status

**Implementation prepared and validated; full registered arm measurements have not run.** This task adds the numerical readouts assigned to Indranil, not a new experimental direction. It leaves the preregistration and every trained model unchanged.

The scientific question is whether the trained toy arms differ in detector error and feature-direction alignment after their encoder energies are matched. This connects the existing fixed-code analysis to the actual trained weights. The present work checks that the measurement code implements that comparison correctly. Passing its software controls does not show that the project's scientific hypothesis is true.

## Measurement, stated precisely

- Hidden activations: h = W x, with each x_i zero with probability S and otherwise independently Uniform[0,1]. The binary target is concept presence, not amplitude reconstruction.
- Use all 100 source concepts, including omitted or weak concepts. A zero column always predicts absence and incurs an error whenever its concept is present. Every nonzero column is read, even below the separate stored-count cutoff.
- The detector projects onto the unit direction of each column and thresholds at half that column's norm. Learned decoder biases are not used. A threshold tie predicts presence, matching the existing A1 convention.
- Before detection, multiply each model's W by a single constant so its total squared encoder norm equals the **standard arm's mean total energy at the same sparsity**, across its recorded restarts. The reference energy is computed from the standard manifest's FPD times hidden width.
- Gaussian noise enters the hidden code, not pixels or the source features. Its **per-coordinate standard deviation** is each registered multiplier {0.05,0.1,0.2,0.4} times that model's clean mean code norm after energy matching. Thus sigma is not the realized Euclidean length of a Gaussian vector. This makes the A1 implementation convention explicit for review; do not silently switch conventions after observing results.
- The clean mean code norm is the already saved manifest readout, scaled by the same energy-matching constant. We do not substitute a new estimate after looking at outcomes.
- Evaluate 100,000 examples per model; batch size 2,000 only limits memory.
- Report expected incorrect concepts per example, fraction incorrect, and MC integration standard error. The latter is computed from per-example total errors; feature errors within an example are not treated as independent observations. It is not a confidence interval across trained networks.
- Report the existing cosine readout for every feature. Zero columns have undefined cosine (JSON null). Its mean uses columns with **original, pre-energy-matching norm >=0.5**; the stored set must not change merely because the readout rescales W. All columns enter each cosine's interference denominator.
- Cosine is a geometric alignment quantity under the specified feature-space setup. It is not a universal adversarial radius or a pixel-space robustness certificate.

## Implementation conventions to review before the sweep

Configuration is in `[exact.week3_a2]` of root `config.toml`. Existing task values are retained. The newly specified simulation seed is 2026102801; NumPy SeedSequence uses [seed, sparsity_index, restart], with separate presence/amplitude/noise streams. The arm name is excluded, providing common random numbers across arms. All noise levels reuse the same inputs/noise. Batching does not change the random draw sequence. This matches the source probability law, not Torch's exact sample sequence from earlier readouts.

The normalization, original stored-mask convention, fifth A1 SAE seed and file interfaces below are explicit implementation choices for review, not changes asserted to have already been frozen by the mentor. The core scientific definitions come from the Week-3 task list and existing A1 code.

## Completed validation and actual numbers

`validation.json` preserves the run at 100,000 examples, presence 0.2, absolute coordinate noise sigma 0.25. The criterion was absolute error <= five MC standard errors plus 1e-5, set in configuration before execution. It is a software check, not a scientific significance test.

| Control | Known expected error | Simulated error | MC standard error | Outcome |
|---|---:|---:|---:|---|
| One orthogonal stored feature | 0.1182001056 | 0.11905 | 0.00102410 | Pass |
| One stored, one omitted feature | 0.3182001056 | 0.32027 | 0.00163426 | Pass |

The expected value comes from the existing midpoint detector: the absent-feature error is the Gaussian tail, while symmetry makes a present Uniform[0,1] amplitude wrong half the time at the midpoint. The omitted second feature adds its presence probability 0.2. These are known checks, not newly discovered laws.

Additional checks pass: simultaneous scaling of weights and coordinate noise leaves decisions unchanged; different batch sizes give identical samples/errors; orthogonal and antipodal cosine cases match their known values; independent scalar inner-product calculations match the vectorized cosine; omission costs and midpoint ties behave as specified; zero/nonfinite inputs are handled explicitly; checkpoint hash/metadata mismatches are rejected; unfinished freeze documents are rejected. An end-to-end unit test uses a made-up checkpoint/manifest and a mocked freeze gate only inside the test. It is not a run on Mahesh's models or evidence of a completed freeze.

Stop decision: the targeted implementation checks pass. No new toy fits, SAE fits, grid readouts, P5 measurements or adversarial-network measurements were performed.

## Reproduce the completed validation

From the repo root:

```sh
uv run --locked python scripts/exact/week3_a2/run.py validate
uv run --locked ruff check
uv run --locked pytest -q
```

The validation writes an ignored `results/week3_a2_validation.json`. Its small committed counterpart is beside this README. No Torch or GPU is required. In the author's Windows workspace, `../enter_iuha.ps1` routes caches/temp files to D:; other machines can use their own workspace-local storage configuration.

## Registered run interface — only after the freeze

Run from the repo root after fetching main. The supplied freeze commit must be an ancestor of `origin/main`, and its preregistration must have no owner placeholders. The operator must still identify the actual approved freeze commit: an automatic check cannot establish mentor approval by itself.

```sh
uv run --locked python scripts/exact/week3_a2/run.py run \
  --freeze-commit ACTUAL_FREEZE_COMMIT \
  --manifest PATH_TO_ARM_MANIFEST.json \
  --standard-manifest PATH_TO_STANDARD_GRID.json \
  --checkpoint-dir PATH_TO_THIS_ARMS_CHECKPOINTS \
  --inclusion PATH_TO_RECORDED_INCLUSION.json \
  --out results/week3_a2/ARM.json
```

Each arm manifest uses the existing B1 `standard_grid.json` layout: `models` rows with arm, sparsity_index, sparsity, restart, weights_sha256, fpd, code_mean_norm; reference `settings` provide grid_points/restarts. A full unique grid is required; checkpoint filenames are `s00_r01.npz` etc. Archives need `w` and JSON `job` metadata; their hashes, dimensions and FPD are checked. If Mahesh's later arm manifests use a different serialization, add a documented input adapter; do not quietly substitute fields or default missing values.

The inclusion file records the decision already required before penalty-arm readouts:

```json
{"kept_sparsity_indices": [0], "excluded_sparsity_indices": [],
 "fixed_before_other_readouts": true, "evidence": "actual owner commit/file"}
```

This one-index example illustrates the schema only; the real lists must partition the entire grid. The same kept set applies to all arms. This small exchange-file schema is a proposal for integration with Mahesh, not an assertion that his file already exists in that form. Arm outputs retain original-weight geometry, normalization factors, risk estimates, configuration, freeze hash and source-file hashes. Existing result files are never overwritten. If a long process is interrupted before output is written, rerun to a new path; this version does not claim resumable execution.

## Remaining delivery

Review these conventions before using the runner, connect the actual arm/inclusion files, and run after the freeze. These are **prepared readouts**, not the completed Week-3 A2 scientific results. No new mathematical theorem is claimed; the implementation uses the formulas already derived in the research notes.
