# Week 2 A2/A3 — preregistration assembly, updated 30 October

## Current status

This is an **unfrozen draft, ready for final review**. All 20 owner fields are filled. The seven requested updates from Monica's final proposal have been incorporated: the decision rule, secondaries, sizing, paper/code differences, Appendix A's count-autoencoder and resolution rows, and the new comparison statistic beside the count entry. The final proposal was read directly through the native Google Docs text tool on 30 October; no Google document was edited. `final_proposal_updates.json` records the document, tab, revision, exact source paragraphs and presentation mapping.

The audit generates the same draft from pinned artifacts and the approved proposal excerpts. Reversing all owner fills, the authorized deadline change and the seven proposal updates recovers the pinned main text exactly. This protects against unrelated edits. No training or week-3 comparison was run.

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

### Owner fields complete; final proposal wording incorporated

- **Set (c):** 42, 43, 44 for each of `robust_CIFAR` and `non_robust_CIFAR`, explicitly confirmed by Monica in the Slack reply supplied on 30 October. This is the same 42-plus-run-index recipe as set (b), not a new seed choice by this audit.
- **Modules:** Monica explicitly extended the formula fallback to every unmerged module on PR #13 on 28 October: "not merged; the specification above governs". Count is now merged in PR #12 at `7b8ff07`; the draft records that merge. The allowed fallback remains for decision/TopK, which are not merged in the checked main snapshot. Replace it with actual merge references if available before freeze; otherwise add those references in dated sections later. This fallback does not mean the implementations exist or P5 is ready to run.
- **Set (a):** Monica explicitly permits registering Salman et al.'s released evaluation preprocessing as the rule, with its settings/version and image IDs recorded under week-3 C5 before measurement. Seed 2001 and size 10000 are supplied. PR #18 merged at `b965a46` now supplies `scripts/set_a/week3_c5/imagenet_val_subset.csv`: 10,000 unique sorted image IDs, ten in each of 1,000 classes. The recorded CSV SHA256 is independently verified. Full dataset listing/sampling was not rerun; no image data were downloaded. The subset script does not itself establish the image preprocessing transforms, so those remain governed by the approved Salman-code rule.
- **C0:** PR #15 changes configuration only and is merged at `076c7b2`. The three seed rows now cite this merge. No teammate branch was edited by this assembly.
- **Timing:** Monica postponed the meeting to Sunday, November 1 and moved the freeze to **Friday, October 30 AOE**. The final written proposal updates supplied by Monica after Thursday's input deadline are now incorporated; do not wait for Sunday's meeting. This branch stays unfrozen, regardless of how many placeholders remain.

The sizing prose and Appendix A now agree with the supplied owner entries: slope 59.16, quarter-response threshold 14.79, and three runs per epsilon (five through X2). The code's mean-loss convention at lambda 0.1 and its conversion to the paper's summed-loss convention are explicitly copied from the final proposal.

The new comparison statistic is a **secondary introduced after P3 failed**, not a replacement validation or a prospective explanation of that failure. It uses eigenvectors of the uncentered second moment and separate positive/negative activity totals (2d shares), followed by exp-entropy. Agreement is Spearman correlation within each input condition across models, with autoencoder fits averaged within each model and scatterplots. The mean contributes to the second moment but need not itself be an eigenvector. The proposal wording is copied, not strengthened by this assembly.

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

All source commits and C4 verification conventions are in root `config.toml`, under `[exact.week2_a2_a3]`. Undoing the owner-field replacements, the explicitly authorized administrative deadline change, and the seven source-backed final-proposal updates must recover the pinned main text byte-for-byte; the executable checks this. The audit does **not** copy its generated draft into `docs/` automatically or merge/freeze anything.

The scope is intentionally limited: assemble the advance record from available evidence, preserve failures, and expose unresolved fields rather than invent values or launch more experiments.

## Checks on 30 October

The audit reports 20/20 owner fields, no remaining owner placeholders, and `ready_for_final_review=true`. It keeps `ready_to_freeze=false` because this branch has not been merged or committed to main as the freeze. The reviewer must check the final proposal copies; the commit on main supplies the freeze timestamp. The Friday October 30 AOE deadline remains in effect. No P5 or registered arm-comparison run was launched.
