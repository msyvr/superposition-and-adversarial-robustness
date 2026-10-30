# Week 2 A2/A3 — preregistration assembly, updated 30 October

## Current status

This is an **unfrozen draft**. The audit fills all 20 of the original owner fields from pinned Git artifacts and preserves the quoted scientific text from the mentor's pinned main-branch preregistration. The sole additional non-owner change is the freeze deadline explicitly extended in Monica's October 28 Slack message to **Friday, October 30 AOE**; the audit records and reverses that administrative change separately. It performs arithmetic on saved results; it does not train networks or run week-3 comparisons.

### Completed and checked

- A1 is approved in PR #9; the proposal/main copy already includes the exact feature-drop condition.
- A2 adds no prospective claims from already observed constructed-case outcomes.
- P3 remains failed: raw Spearman 0.5505087962 against 0.9. The registered fallback is preserved. The selected-fit mechanism is documented separately in PR #14.
- P4 passes on ten comparable reference points; maximum absolute gap 5.09723697%. The source comparison excludes reference points outside the team's grid.
- Saved penalty tuning at S=0.9 has a +1.44% FPD gap within the 2% tuning criterion. It is a dry-run tuning check, not the week-3 arm-comparison result.
- C4 supplied: Figure 8b readings give slope 59.16 and quarter-response threshold 14.79. Independent arithmetic gives global-rescale sigma 0.0152437526604; half-widths 1.8590767150 (three runs), 1.3579500720 (five), 2.4416326957 (endpoint fallback). The owner's decision is **three runs per epsilon, five through X2**. This verifies arithmetic on the supplied figure readings, not a separate digitization or guaranteed future precision.
- The updated C3 result files give the same model-level raw and rescaled counts as the original pinned files. No baseline recomputation is necessary.
- SAE seeds 1001–1004 and image-order seed 42 are recorded in C0's `config.toml`, pinned to PR #15's commit. PR #15 is now merged at `076c7b2`; the draft cites its actual merge reference.
- Epoch-200 `model.pt` is correct under the mentor's corrected recipe on main. The former best-versus-final checkpoint blocker is removed.
- Main's toy attack correction is retained: each input's own norm for training, mean norm for vulnerability measurement.
- The redundant `docs/week2_prereg_review.md` is removed; this README is the task's single review note.
- The P4 table and following P3 bullet have a blank line between them.

### Owner fields complete; final proposal wording still pending

- **Set (c):** 42, 43, 44 for each of `robust_CIFAR` and `non_robust_CIFAR`, explicitly confirmed by Monica in the Slack reply supplied on 30 October. This is the same 42-plus-run-index recipe as set (b), not a new seed choice by this audit.
- **Modules:** Monica explicitly extended the formula fallback to every unmerged module on PR #13 on 28 October: "not merged; the specification above governs". Count is now merged in PR #12 at `7b8ff07`; the draft records that merge. The allowed fallback remains for decision/TopK, which are not merged in the checked main snapshot. Replace it with actual merge references if available before freeze; otherwise add those references in dated sections later. This fallback does not mean the implementations exist or P5 is ready to run.
- **Set (a):** Monica explicitly permits registering Salman et al.'s released evaluation preprocessing as the rule, with its settings/version and image IDs recorded under week-3 C5 before measurement. Seed 2001 and size 10000 are supplied. PR #18 merged at `b965a46` now supplies `scripts/set_a/week3_c5/imagenet_val_subset.csv`: 10,000 unique sorted image IDs, ten in each of 1,000 classes. The recorded CSV SHA256 is independently verified. Full dataset listing/sampling was not rerun; no image data were downloaded. The subset script does not itself establish the image preprocessing transforms, so those remain governed by the approved Salman-code rule.
- **C0:** PR #15 changes configuration only and is merged at `076c7b2`. The three seed rows now cite this merge. No teammate branch was edited by this assembly.
- **Timing:** Monica postponed the meeting to Sunday, November 1 and moved the freeze to **Friday, October 30 AOE**. Input on the four decisions remains open through Thursday, October 29. Incorporate the written approved proposal updates before Friday's freeze; do not wait for Sunday's meeting. This branch stays unfrozen, regardless of how many placeholders remain.

The original sizing prose still quotes provisional slope/threshold estimates of about 100/25, marked as estimates. The supplied owner entries now give 59.16/14.79; the mentor should update the proposal and copied prose so they agree before the freeze. The audit does not silently rewrite that quotation.

The new comparison statistic and judgment calls are **mentor-owned proposal changes**, not open owner placeholders. The original main copy is preserved until the proposal/main wording is updated. Monica has agreed to the within-condition Spearman test, averaging SAE seeds per model and showing scatterplots; the final proposal wording still needs to be supplied, and that discussion is not silently converted into frozen Methods text here.

## Interpretation note for A2

For a hypothetical interference-free stored feature with presence probability 0.1, Uniform[0,1] active amplitude and midpoint threshold 0.5, half of present amplitudes are missed in the noiseless case. The resulting five expected errors per 100 features are a reference calculation, **not** a fixed additive error contribution or universal lower bound in trained codes. Interference and noise can rescue errors as well as create them. Do not subtract five from every arm's measured risk.

## C3 integration status

Ashlesha moved the implementation to `src/iuha/measures/count.py`, added package initialization and changed tests to `from iuha.measures import count as C` on PR #12. These path/import changes are visible at the pinned review commit. Her changes include new early-stopping/deep-copy and adversarial-seeding tests. PR #12 is now merged, and this refreshed assembly branch passes all 30 repository tests, including the count and ImageNet subset tests. The audit also verifies that the saved numerical baseline counts are unchanged. Unit tests do not constitute a rerun of the baseline scientific fits.

## Optional X5

The conditional derivation/code are prepared. Numerical P5 forecasts still require the actual c=1 activations and SAE weights/biases. They must be committed before the other scales run to count as prospective predictions. This assembly does not inspect P5 outcomes or claim X5 has been completed.

## Reproduction

From the repository root:

```sh
uv run --locked python scripts/exact/week2_a2_a3/audit.py
uv run --locked ruff check
uv run --locked pytest
```

The audit obtains the pinned artifacts with `git show`, recomputes P3/P4/C4 arithmetic and writes `results/week2_a2_a3/proposed_prereg.md` and `audit.json`. Outputs and source snapshots remain in ignored `results/`. The small checked `audit.json` is committed beside this script. Fetch source branches if the pinned objects are absent in a shallow clone.

All source commits and C4 verification conventions are in root `config.toml`, under `[exact.week2_a2_a3]`. Undoing the owner-field replacements and the explicitly authorized administrative deadline change must recover the pinned main text byte-for-byte; the executable checks this. The audit does **not** copy its generated draft into `docs/` automatically or merge/freeze anything.

The scope is intentionally limited: assemble the advance record from available evidence, preserve failures, and expose unresolved fields rather than invent values or launch more experiments.

## Checks on 30 October

The audit reports 20/20 owner fields and no remaining owner placeholders, but deliberately keeps `ready_to_freeze=false`: the final mentor-owned Methods wording has not yet been found in the main-branch/document content available to this check. Lint and all 30 repository tests pass after integrating main. No P5 or registered arm-comparison run was launched. The Friday October 30 AOE deadline remains in effect.
