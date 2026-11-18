# Week 6 A4 / D3: manuscript claims and toy wording check

From my agent: AI-assisted checks and handoff prepared for Indranil on November 17, 2026. They do not substitute for author/mentor review.

`audit_toy_text.py` independently computes Welch intervals from B9's saved per-restart values and checks the actual short-paper toy text viewed in shared Overleaf on November 17. Run `uv run python scripts/exact/week6_a4/audit_toy_text.py`.

The saved text states 100 features, 20 dimensions, 30 sparsities, ten restarts, 26 retained sparsities, FPD decrease 0.416 [0.409, 0.422], interference decrease 0.00411 [0.00403, 0.00419], vulnerability adversarial minus penalty 0.0167 [0.0159, 0.0176], and two scale-artifact outcomes. The latter values and outcomes agree. FPD is 0.415454677: use **0.4155 [0.4092, 0.4217]** to avoid double rounding. The caption's lowest penalty mean at each sparsity is descriptive, not a separate significance test. “As published” describes the direction; these numerical estimates come from this reproduction.

This is a manuscript-number check using existing summaries, not new training, a new experiment, or independent validation of the measure definitions. Mahesh's section was left unchanged. Existing #70 replays the saved analysis and eleven images separately.

## Shared draft pass

Transferred Indranil's introduction, related work, measures, discussion and working full-paper abstract into `sections/`, plus only his marked toy account paragraphs. The source remains in Overleaf, per the drafting guide. Added only his scale/interpretation material to each shared appendix, retaining the existing placeholder for other owners.

The current short-paper abstract and ResNets section and the full-paper real-network, set (c) and comparison sections still contain placeholders. A final whole-paper read, page count and submission clearance cannot be certified until those sections are assembled. Other owners' sections and root-file text were not changed.

The bibliography has an existing BibTeX error at `references.bib:52` (a percent comment after the Stevinson author field). Reported for the owner; not edited. The source author lists/citation keys were read before insertion, and the new sections use the existing keys.

## Checks and baseline limitation

Ruff is run on the whole checkout. The current main-based suite reports **547 passed, 4 failed, 1 skipped** (316.16 seconds). All four failures are the existing `test_b2_recheck.py` exact report-equality cases. Independently comparing their regenerated reports against the committed reports shows all B2 verdicts agree; only floating-point residual fields differ, by at most 1.26e-15. `baseline_test_failures.json` preserves every differing field. This package changes no B2 code, tests, measure definitions or scientific settings. Do not report the repository suite as passing on this Windows runtime.

`docs/claims.md` records the source paths, replay routes and scope for the new owned prose. `pretravel_review_input.md` supplies A3's review-ready proposal; it is **not an approved preregistration**, and no future measurement is launched by this PR.
