# arXiv v2 toy wording update

December 12, 2026. AI-assisted author-requested edit after Monica's review of the preview audit. This is a reporting correction using existing saved readouts, with no new mathematical result, fit, attack, or outcome rule.

Only `aaai/toy.tex` was edited in shared Overleaf: the unqualified sentence about robustness gain was replaced, and an absolute-error paragraph was inserted before the existing figure. `arxiv_v2_inserted_wording.tex` records the exact two passages. The remaining original source, including the fixed-energy interference and stored-count comparisons, was preserved; full-source clipboard comparison matched the expected targeted transformation exactly. No X3 source or shared full-paper section was edited.

The absolute attacked-error values and interval trace to `toy_absolute_errors.json`, `wording_evidence.json`, `source_pins.json`, and the standalone replay script in this folder. The aggregation is one mean across the 26 retained sparsities per restart, followed by the existing unpaired Welch interval across ten restart means per arm. This convention does not model shared-seed covariance. The evaluation is the saved one-step attack, not a stronger-attack test.

Both `main-aaai.tex` and `main-arxiv.tex` were compiled in Overleaf. The short-paper log reported zero errors, one float-placement warning (`h` changed to `ht` in `aaai/appendix.tex`), and underfull-box information. The arXiv build completed with one warning; no full new release/sign-off, code URL verification, or whole-paper audit is claimed. The current Overleaf compile target was set to `main-arxiv.tex` for the arXiv check.

The earlier proposal and validation files retain their historical preparation scope. This record describes the subsequent shared edit, not a change to those earlier validation timestamps. The full-suite result in `validation.json` is historical; the reporting-only additions here require a focused replay and Ruff, not new training or attacks.
