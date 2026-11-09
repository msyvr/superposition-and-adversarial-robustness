# X5: c=1-only quantitative scale forecast

This task applies the previously prepared diagonal-Gram prediction rule, without changing it using P5 outcomes. It is exact only for the fixed orthogonal-decoder coding problem described in the existing derivation notes; it is an approximation for the learned overcomplete tied SAE.

The rule is copied unchanged from the October 26 working package. ORIGINAL_PROTOCOL.md and ORIGINAL_RULE_DRAFT.md preserve its pre-existing scope, baseline applicability gate, 5% proposed forecast tolerance and failure stopping rule. Those tolerances are proposed conventions, not retroactively approved team rules. The operational configuration is [exact.week3_x5] in config.toml.

Input scope: only the c=1 activations and five fitted SAEs for epsilon=0 run0 layer4.1, clean inputs, lambda0.1. Do not read other-scale or matching-penalty fit results to modify this forecast. No new SAE fits are run by this task. Five P5 seeds are 1001–1005, explicitly recorded here; the earlier constructed-case seed table alone did not register their reuse for P5.

Status: rule committed before this task computes any real-data forecast. Large inputs remain private and outside Git. Numerical results, provenance, independent baseline-count verification and applicability failures will be added truthfully. A failed baseline gate means no applicable quantitative forecast is claimed and the formula is not repaired using target results.

## Completed c=1 check (November 2, CT; November 3 UTC)

The five source SAE counts were independently replayed with the shared count implementation and all 160,000 image-position rows. Maximum difference from the owner's saved values is below 0.000001. Activations and all five weight files match their manifest SHA256 values. Source HF revision: `628480bdc872429e635bf6f36d18f58aa684dbcb`. No SAE was trained here; no other-scale or matching-penalty result was read.

| Seed | Replayed count | Approximation at c=1 | Relative error | Proposed 5% gate |
|---|---:|---:|---:|---|
| 1001 | 52.366097 | 49.298052 | 5.8586% | FAIL |
| 1002 | 55.067202 | 53.309777 | 3.1911% | pass |
| 1003 | 56.102924 | 53.364798 | 4.8803% | pass |
| 1004 | 54.401279 | 48.989132 | 9.9483% | FAIL |
| 1005 | 55.026460 | 52.369268 | 4.8286% | pass |

**Decision: baseline applicability fails.** The pre-existing rule requires every seed to pass; seeds 1001 and 1004 fail. We retain the numerical curves but make no claim of an applicable quantitative forecast. We do not change the tolerance, remove seeds, recalibrate the formula, or fit a replacement using target outcomes. This does not alter P5's registered empirical scale-response, matching-penalty, or TopK tests.

Approximation-only five-seed means at c = 0.5, 1, 2, 4 are 42.865875, 51.466205, 57.082674, 60.312751. These are model outputs, not observed P5 target results. The actual c=1 mean is about 54.592792.

The off-diagonal Gram diagnostic is reported per seed in forecast.json. The dictionary has 2048 atoms in 512 dimensions and cannot have mutually orthogonal nonzero atoms. A failed check does not identify a unique cause: dictionary interference, learned bias, and the difference between tied-SAE training and fixed-decoder coding all remain limitations. No extra exploration was launched to select a favorable predictor.

## Reproduce

Place the manifest, download_revision.json, activations_clean.pt and seed_1001.pt through seed_1005.pt in a private artifact directory. Use the manifest paths and hashes and the pinned HF revision. From this worktree's repository root:

```sh
uv run python scripts/exact/week3_x5/run.py --artifacts /path/to/private/c1 --out /path/to/new_forecast.json
uv run python scripts/exact/week3_x5/plot.py
```

The computation is CPU-only and trains no model. The forecast output path must not already exist. run.py loads the team config, independently replays baseline counts, verifies hashes, applies the unchanged October 26 predictor, and records all five cases. The unsmoothed approximation implementation and the published 1e-10-smoothed effective count differ slightly; both baseline readouts are recorded, and the discrepancies are far too small to explain either failed 5% gate.

## Timing and registration

Rule commit `8470b09` and adapter commit `b3234d8` were pushed before the numerical evaluation. This task consumed only c=1 inputs at the pinned HF revision. The owner reported starting only c=1 and the agreed sequence holds later scales until X5's dated record. Actual absence of target work elsewhere still requires owner confirmation; a local output timestamp alone is not prospective evidence. The appended preregistration section is a proposed reviewed record of the failed applicability check, not permission to rewrite frozen hypotheses.

## Mentor clarification and owner confirmation (November 3)

Monica's approval requests that the fourth frozen P5 prediction remain tested: compare each c=0.5,2,4 actual five-seed mean with the committed curve using the 5% relative tolerance fixed at 8470b09; all three must pass. The failed c=1 applicability check is reported alongside that test and does not withdraw it. No forecast, seed or tolerance changes. Ashlesha confirms in PR #28 that only the c=1 fits existed before 6f949c5 and the other scales/penalties ran afterward, resolving the timing condition. The P5-specific seed configuration is now [seeds].p5_autoencoder on main (PR #27), with values1001-1005.
