# Week 3 A2: matched-detector robustness readouts

## Status

**Completed November 3, 2026:** 900 models (300 per arm), 100,000 examples per model, four registered noise levels. All 900 source checkpoints passed SHA256, embedded metadata, dimension and FPD checks. The frozen protocol and all trained weights are unchanged. The historical implementation checks are retained below.

The scientific question is whether the trained toy arms differ in detector error and feature-direction alignment after their encoder energies are matched. This connects the existing fixed-code analysis to the actual trained weights. The work now includes both the earlier implementation checks and the completed trained-arm measurements. The measurements are descriptive readouts; they do not replace the registered B9 vulnerability decision.

## Completed trained-arm results

Each number below is the mean expected incorrect concepts per example (out of100), averaged over the predefined 26 sparsities, indices4–29, then over ten trained restarts. The plus/minus value is the standard deviation across those ten restart means; it is not the Monte Carlo integration error or a confidence interval. B7 kept every sparsity.

| Coordinate sigma / own matched mean code norm | Standard | Adversarial | Penalty |
|---|---:|---:|---:|
| 0.05 | 32.1301 ± 0.2154 | 33.4462 ± 0.6824 | 33.1491 ± 0.1472 |
| 0.1 | 32.6318 ± 0.1986 | 33.7898 ± 0.6482 | 33.5014 ± 0.1270 |
| 0.2 | 34.8549 ± 0.1722 | 35.7039 ± 0.5845 | 35.4622 ± 0.0926 |
| 0.4 | 39.3237 ± 0.1480 | 39.8846 ± 0.4629 | 39.7256 ± 0.0769 |

Over this predefined range, standard has lower aggregate error than both other arms at all four noise levels: all eight Welch 95% intervals for adversarial-minus-standard and penalty-minus-standard exclude zero. **Adversarial and penalty are not statistically distinguished**: their intervals include zero at every level, even though the adversarial point means are higher. This does not establish equivalence between them. The adversarial-minus-standard point differences are +1.3161, +1.1580, +0.8491 and +0.5609 incorrect concepts per example. Rankings vary by sparsity; the aggregate does not mean one arm wins at every point.

| Relative coordinate noise | Adversarial minus penalty | Welch 95% interval |
|---|---:|---:|
| 0.05 | +0.2971 | [−0.20, +0.79] |
| 0.10 | +0.2885 | [−0.18, +0.76] |
| 0.20 | +0.2417 | [−0.18, +0.66] |
| 0.40 | +0.1591 | [−0.17, +0.49] |

The intervals use ten independent restart means per arm, each averaged over indices 4–29, with Welch degrees of freedom. They describe uncertainty across trained restarts, not Monte Carlo integration error; they were added in response to review without changing any measurement or adding a decision rule. Full-precision intervals for all twelve contrasts are in summary.json.

The original stored-feature cosine means over the same range are standard0.637144, adversarial0.657901, penalty0.655209. A higher stored-set cosine is not accompanied by lower aggregate all-concept detection error here. Stored sets differ between models, and noise uses each model's own matched norm; this report does not isolate a unique cause of that discrepancy.

![Energy-matched detector errors](energy_matched_detection_error.png)

Horizontal axis: toy training sparsity S. Vertical axis: expected incorrect concepts per example. Panels use the four relative coordinate-noise levels; bands show SD across ten trained restarts. The dotted line marks the predefined superposition-range start. These are Gaussian hidden-space noise readouts under a fixed midpoint detector, not pixel attacks or the toy's trained decoder.

![Stored-feature geometry](feature_alignment.png)

Geometry uses original weights and the original norm>=0.5 stored mask. The plotted means use each model's own stored set, not a common feature cohort.

## What this adds to the paper

This connects the existing fixed-code detector/geometry definitions to the actual trained toy arms after encoder-energy matching. It supplies A2's readouts and preserves unfavorable or nonuniform rankings. B9's vulnerability uses a different perturbation/readout and normalization; its registered scale-artifact classification is unchanged. Do not use this A2 ranking as a replacement pass/fail rule.

**Noise convention:** sigma here is the standard deviation of each of 20 hidden coordinates. The root-mean-square noise norm is sqrt(20)*sigma, approximately 4.47*sigma; the mean norm is approximately 4.42*sigma. The real-network readout's sigma denotes the noise norm instead. These parameters must not be compared as if they had the same meaning; this readout retains the approved per-coordinate convention.

**Pinned upstream evidence:** the inputs are verified against B7/B8 at fbf6a73809eff6353174557bed00d04dcc36089e on #26. If its checkpoints, readouts or inclusion change before #26 merges, recheck the manifests and affected results before using this snapshot as evidence for that revised version. An upstream code edit alone does not silently replace these pinned measurements.

## Data provenance and independent checks

- All 900 registered filenames were downloaded from the shared Drive folders and match the SHA256 values in Mahesh's committed B8 records. The additional adversarial s29_r00.npz is outside the registered restarts1–10 and was not used. No sparsity was excluded.
- The compact input manifests preserve all required B8 field values, with original-file SHA256 and generating-code provenance. Input inclusion is a documented schema adapter of B7's unchanged kept/excluded lists, source hash712fa9a7fef853d0831db6b5795bb669c085353678142867662eba3e9d3accd5; owner commitdd8b2bf, source snapshotfbf6a73809eff6353174557bed00d04dcc36089e.
- Freeze: a0564d79b3cd0c1a3fb540cd9337b4fb0e02c79d. The approved numerical run.py/readout.py and configuration were unchanged during execution; execute.py only delegates the simulation call and writes timing/progress.
- Historical raw text hashes identify the Windows execution bytes and remain unchanged in the original readouts/provenance. `portable_provenance.json` adds LF-normalized hashes of the pinned numerical source/configuration and input manifests; `python scripts/exact/week3_a2/check_provenance.py` verifies them from Git objects on Windows, Linux or macOS. The measurement's original config is checked at its recorded commit, not against later additions to main. Binary NPZ hashes remain byte-exact.
- Python3.13.16, NumPy2.5.3, CPU; two BLAS threads per independently executed arm. Full arms took approximately438,437 and435seconds. No model or SAE fitting, no NCSA access.
- All900 stored counts and geometry means match the B8 readouts; maximum cosine discrepancy3.34e-16. Restart-first aggregate means independently agree within7.11e-15.
- A separate feature-by-feature detector calculation matches every decision count on nine fixed actual checkpoints (three sparsities per arm),256examples each, allfournoise levels. This is a bounded implementation check, not an independent rerun of all90million model-example evaluations.

## Result files and replay

The three *_readouts.json files retain the full producer outputs; model_readouts.csv contains3,600model/noise rows; sparsity_readouts.csv contains360arm/sparsity/noise rows. restart_readouts.csv, arm_summary.csv, summary.json and verification.json supply the compact summaries and checks. Private NPZ weights remain outside GitHub.

```sh
python scripts/exact/week3_a2/prepare_inputs.py --source-dir /path/to/committed_B8_files --checkpoint-root /private/toy_arms --freeze-commit a0564d7 --out scripts/exact/week3_a2/inputs
python scripts/exact/week3_a2/execute.py --arm standard --checkpoint-root /private/toy_arms --progress-dir /private/execution_logs --out /path/to/new_standard_readouts.json
```

Run the same execution command for adversarial and penalty with distinct new outputs. Never overwrite the retained original outputs. For independent aggregation/plots with the committed outputs:

```sh
python scripts/exact/week3_a2/summarize.py
python scripts/exact/week3_a2/verify_results.py --source-dir /path/to/committed_B8_files --checkpoint-root /private/toy_arms
```

Set NumPy/Matplotlib caches and temporary storage to the research workspace before running. The source files are the readouts_* JSONs in scripts/toy/week3_b8/ at the recorded source snapshot. Copy scripts/toy/week3_b7/inclusion.json from that snapshot into the same source directory. The adapter checks its pinned SHA256; no private preparation record is needed. The input verification record preserves the exact provenance.

Final repository validation: Ruff clean; all 109 tests pass. The numerical measurement sources and root configuration have no diff from the base commit.

## Original measurement contract and implementation history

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

## Historical implementation validation (before the scientific sweep)

`validation.json` preserves the run at 100,000 examples, presence 0.2, absolute coordinate noise sigma 0.25. The criterion was absolute error <= five MC standard errors plus 1e-5, set in configuration before execution. It is a software check, not a scientific significance test.

| Control | Known expected error | Simulated error | MC standard error | Outcome |
|---|---:|---:|---:|---|
| One orthogonal stored feature | 0.1182001056 | 0.11905 | 0.00102410 | Pass |
| One stored, one omitted feature | 0.3182001056 | 0.32027 | 0.00163426 | Pass |

The expected value comes from the existing midpoint detector: the absent-feature error is the Gaussian tail, while symmetry makes a present Uniform[0,1] amplitude wrong half the time at the midpoint. The omitted second feature adds its presence probability 0.2. These are known checks, not newly discovered laws.

Additional checks pass: simultaneous scaling of weights and coordinate noise leaves decisions unchanged; different batch sizes give identical samples/errors; orthogonal and antipodal cosine cases match their known values; independent scalar inner-product calculations match the vectorized cosine; omission costs and midpoint ties behave as specified; zero/nonfinite inputs are handled explicitly; checkpoint hash/metadata mismatches are rejected; unfinished freeze documents are rejected. An end-to-end unit test uses a made-up checkpoint/manifest and a mocked freeze gate only inside the test. It is not a run on Mahesh's models or evidence of a completed freeze.

Historical stopping decision: the implementation controls passed before the trained-arm sweep. That earlier check performed no fitting or grid measurements; the November3 full readouts above supersede the old prepared-only status.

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

## Delivery status

The trained-arm readouts, plots, input verification and documented adapters are complete. The work is submitted for review with all raw numeric outputs; no new mathematical theorem or replacement registered decision is claimed.
