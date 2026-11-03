# One unseen c=3 SAE scale/penalty check

**Preparation only: no scientific fit has run.** This is a separate supplementary c=3 validation for review. It does not revise the frozen P5, change its original seven conditions, replace the failed original X5 forecast, or replace Ashlesha's Week 4 C3 calibration task.

## Explicit execution instruction, November 3, 2026

After this preparation, the user explicitly instructed the agent to **run the check and then update the write-up**. The research branch therefore supports a separate `--execution-mode user-authorized-branch`. `user_execution_authorization.json` records that instruction and its scope. This is not a mentor approval, an owner attestation, a merge to team main or a claim that team review has completed. The ordinary `reviewed-main` mode and its original review checks remain available and remain the default.

The user-authorized mode requires the exact source/configuration in a committed protocol, the committed bounded HF metadata audit, and explicit disclosure that mentor review and owner confirmation are pending. Neither proposed condition appeared in the accessible HF snapshot or was inspected as an actual fit by this agent; absence of private/local runs elsewhere is unknown. Use that limited description of unseen status. The forecast is still numerically committed and pushed before any target fit. No model, seed, optimizer, tolerance or source pin is relaxed by this execution mode.

All ten fresh fits explicitly disable both matmul and cuDNN TF32, before fitting starts, and record those flags plus runtime/GPU information. This is a fixed precision convention for this supplement, not a mid-run change to the shared SAE loss or optimizer.

For the user-authorized branch execution, add `--execution-mode user-authorized-branch` to each `references`, `predict`, `targets` and `report` command below and use the pushed branch protocol commit. The protocol commit need not be on main in this mode. Do not create a fictitious `authorization.json` or mark an absent approval as received. At this execution-protocol commit, no scientific fit has run yet.

## Why this experiment exists

The original X5 diagonal-Gram curve, computed from five c=1, lambda=0.1 SAEs, failed its baseline gate and the three target-scale checks. The exact mathematical reference still holds under its fixed orthogonal-decoder assumptions. The actual tied ReLU SAE also has an exact objective identity:

`L_lambda(W, c*b; c*X) = c^2 * L_(lambda/c)(W, b; X)`.

This maps corresponding solutions, not arbitrary Adam trajectories or a unique count curve. P5's existing count means nevertheless agree with their matched-penalty reference means to 0.63%, 1.70% and 2.16%, within the registered 5% convention. Those outcomes have already been seen. This supplementary task asks whether the same numerical relation predicts **one unseen scale** when its forecast is committed before target fitting.

It is **reference-fit-assisted**: five additional unscaled SAEs at lambda=0.1/3 are needed to predict the five c=3, lambda=0.1 SAEs. It is not a closed-form baseline-only predictor or a cheaper substitute for fitting the reference SAEs. P3's failed stored-feature interpretation stays separate.

## Locked question and stopping rule

One standard set-(b) run-0 CNN; clean layer4.1 activations; the same 10,000 test images and `[10000,512,16]` tensor. Its SHA256, HF path/revision, seeds and full SAE settings are under `[exact.week4_sae_scale_validation]` in `config.toml`.

1. Five **references**: unscaled activations, lambda computed as Python `0.1 / 3.0` (full precision), seeds 1001–1005.
2. Commit their five-seed mean as the numerical **forecast**, including every input/fit/weight hash.
3. Five **targets**: activations multiplied by 3, lambda=0.1, the same seed labels.
4. Independently replay retained counts, then report `abs(target_mean-reference_mean)/reference_mean <= 0.05`. All five seeds enter each mean. Paired residuals are descriptive; this is a point-estimate convention, not a confidence-interval equivalence test.

Stop after this one ten-fit comparison, pass or fail. Do not drop seeds, tune settings, select another scale after seeing outcomes, add TopK, or alter the original X5 curve. No inference about five independent CNNs is justified by five SAE seeds.

## Original reviewed-main route and its requirements

- The code and synthetic tests are ready for review. It calls the shared, unmodified `count.py`; the LF-normalized SHA256 pins its source from main `dc46fdff93f70dee76779cb592bb37095e34cc92` and tolerates Windows CRLF checkout only.
- `hf_preparation_audit.json` found no c=3, matching-reference or new-task paths in the accessible HF snapshot. **This does not prove that no private/local run exists.** Ashlesha must confirm that neither condition has already been fitted or inspected.
- Monica must review the supplementary protocol and its dated preregistration section; Ashlesha is the teammate reviewer. The usual README review/merge rules apply.
- After review and owner confirmation, complete `authorization.json` from the example, with the exact protocol digest printed by `inspect`, the actual mentor-review URL and owner confirmation. It must be committed with the reviewed protocol and merged to main before any fit. The program validates this record, not the truth of a human attestation or the review URL independently.
- Refresh `origin/main` before launch. Pass its reviewed protocol commit explicitly. All source files and protocol values must match that commit. The example remains `approved: false` and cannot enable a fit.

## Storage and reproduction

All weights, activation files, caches and temporary outputs stay outside tracked task files. From the repository root, put the existing hashed P5 activation file in private storage. Configure `HF_TOKEN` privately with write access to `algoverse-iua/week2-c1-checkpoints`; do not paste it in command lines, Slack, Git or logs. Route `TEMP`, `TMP`, `HF_HOME` and `TORCH_HOME` to private workspace/scratch storage before execution. The code reuses this activation file and never reloads/retrains the CNN.

Preparation, no fitting:

```sh
uv run python scripts/exact/week4_sae_scale_validation/run.py inspect
uv run ruff check
uv run pytest
```

After the blocking review/confirmation is resolved, commands have this form. Replace the placeholders with actual committed evidence; do not use the preparation commit as an approval.

```sh
uv run --with huggingface_hub python scripts/exact/week4_sae_scale_validation/run.py references \
  --protocol-commit REVIEWED_MERGED_COMMIT --work results/week4_sae_scale_validation \
  --activations /private/path/activations_clean.pt --device cuda --upload

uv run python scripts/exact/week4_sae_scale_validation/run.py predict \
  --protocol-commit REVIEWED_MERGED_COMMIT --work results/week4_sae_scale_validation \
  --activations /private/path/activations_clean.pt
```

`predict` independently replays the five reference counts on the CPU and writes **only** `forecast.json` beside this README. Commit and push that numerical forecast before fitting a target. The predictor reads no target records and refuses if local target records exist. A timestamp is not proof of absent work elsewhere; the owner record is required too.

```sh
git add scripts/exact/week4_sae_scale_validation/forecast.json
git commit -m "Record supplementary c3 count forecast before target fits"
git push

uv run --with huggingface_hub python scripts/exact/week4_sae_scale_validation/run.py targets \
  --protocol-commit REVIEWED_MERGED_COMMIT --prediction-commit NUMERIC_FORECAST_COMMIT \
  --work results/week4_sae_scale_validation --activations /private/path/activations_clean.pt \
  --device cuda --upload

uv run python scripts/exact/week4_sae_scale_validation/run.py report \
  --protocol-commit REVIEWED_MERGED_COMMIT --prediction-commit NUMERIC_FORECAST_COMMIT \
  --work results/week4_sae_scale_validation --activations /private/path/activations_clean.pt
```

Target fitting requires the forecast commit to contain the numerical record and be an ancestor of HEAD. It verifies the forecast against all five original reference files/hashes. The code cannot establish remotely published timing by itself: push the forecast first and retain its link.

Each fit saves `sae.pt` and `fit.json` privately, including full-precision lambda, source/configuration/input hashes, seed, fitting diagnostics, count and prediction commit. Stage manifests retain all five hashes. Weights, fit records and completed stage manifests upload to the task's distinct HF prefix. The code refuses a different remote artifact, checks existing slots before fitting, and never overwrites a partial local fit. A failed upload can be retried from the verified local fit without retraining. A stale crash lock or partial fit requires review; preserve it rather than deleting it to force a rerun.

`report` independently replays all target counts before producing `outcome.json`. Commit the small final summary, paired residuals and plot beside the task only after the one comparison completes. Large weights and raw activations remain private.

## Validation performed

Synthetic fixtures test full-precision reference lambda, five-seed completeness, wrong hashes/settings rejection, merged-source authorization, owner-unseen attestation, committed-forecast gating, duplicate locks, non-retraining of valid retained fits, and the distinction between a mean gate and per-seed residuals. The fitting entry point is stubbed in these tests: **zero optimizer steps** and no research data. `inspect` reports no fit and no result. The HF audit is a metadata snapshot, not a scientific outcome.
