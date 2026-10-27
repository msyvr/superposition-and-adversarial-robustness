# Week 2 A2/A3 — 27 October evidence update

## Completed work

`audit.py` reads pinned Git artifacts, independently recomputes the saved P3 correlations, P4 gaps and C3 baseline dispersions, and prepares `proposed_prereg.md`. It fills 13 of the 20 owner fields. A reversal check reconstructs main byte-for-byte after undoing those replacements: no quoted prediction, decision rule or other non-owner text is rewritten.

- A1 is approved by Monica in PR9; both conventions are confirmed and the drop-condition amendment is already on main.
- A2 adds no prospective predictions from already observed A1 results. The amended proposal table governs.
- P3 fails: raw correlation 0.5505087962 versus 0.9; this is retained as failure.
- P4 passes: ten comparable reference points, maximum absolute gap 5.09723697%; five out-of-grid points are excluded.
- B4's saved tuning calculation has a +1.44192643% gap within its 2% tuning criterion. This is a dry-run tuning check, not an arm comparison or a successful grid inclusion test.
- Independent review checks 1800 saved toy SAE fit means; it does not retrain 1800 SAEs.
- C3 baseline JSON is now available in PR12. Model-level global-rescale dispersion is independently recomputed. The resulting 122*sigma and 89*sigma projections are provisional uses of the rounded preregistration factors, not completed owner C4.

## Review and freeze blockers

1. C3 tests use `from count import ...`, while the submitted file is `src/iuha/measure/count.py`. Unchanged tests fail collection. Adding that directory to the path diagnostically makes all 15 pass; the submitted package/import paths need a proper owner fix. The contract uses plural `measures/`.
2. C1 separately saves final `model.pt` and best `best_model.pt`; C2 and C3 load final `model.pt`. Preregistration section 8 specifies the best-test-accuracy epoch. Monica must choose whether to amend the recipe or align extraction with it. No assumption that final and best weights coincide is made.
3. C4 still needs the Figure 8b digitization/slope, complete resolution projections and final three-versus-five decision from its owner.
4. The count and decision modules exist on branches but have not merged; merge commit references cannot yet be supplied. TopK's documented formula fallback is available, but implementation ownership remains unconfirmed.
5. Set-(a) ImageNet subset seed/image IDs and set-(c) seeds remain owner inputs.
6. The quoted Appendix A says the toy training attack uses the mean norm, while corrected code and owner evidence distinguish own-norm training from mean-norm measurement. This copied-text mismatch requires mentor reconciliation; the quotation was not silently changed.

## Midpoint-detector reference for A2

For an interference-free stored feature, presence probability 0.1 and Uniform[0,1] active amplitude, a midpoint detector misses the half of present amplitudes below 0.5. The noiseless reference is 0.05 errors per feature or 5 per 100 stored features. It is a hypothetical no-overlap readout reference, not a realizable 100-orthogonal-directions construction in width 20, and not a universal additive component or lower bound. Interference and noise can rescue as well as create errors. Do not subtract five from every risk and attribute the remainder entirely to geometry.

## Optional X5

Monica's 27 October message confirms no P5 scales have run and asks Ashlesha to fit c=1 first and provide activations and SAE weights. Prospective timing is therefore confirmed as of that message; numeric forecasts still await those actual artifacts. The prior orthogonal formula/approximation interface remains unchanged. No P5 outcome was inspected or fabricated.

## Reproduce

From the workspace root, use the existing D-drive storage wrapper:

    uv run python scripts/exact/week2_a2_a3/audit.py

`audit.json` records exact source commits, hashes, arithmetic and unresolved fields. `review/` contains independent test results, source excerpts and arithmetic checks. This is an unfrozen draft, not completion of A3.

The executable reads pinned source commits through iuha.config.load(). Generated snapshots and the proposed draft go to ignored results/week2_a2_a3/. The committed summary is arithmetic on existing artifacts, not new training. The draft in docs/prereg.md is not a main-branch freeze.
