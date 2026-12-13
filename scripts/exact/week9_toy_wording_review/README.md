# Toy wording review: Indranil's account paragraphs only

AI-assisted proposal prepared December 12, 2026; author review required. This is a separate Track A handoff folder. **It is not a diff against current shared Overleaf, not an edit of Mahesh's toy section, and not permission to replace other authors' text.** The proposed TeX derives from Indranil's local December 11 account block and condenses only that account; author review must decide how it fits the live manuscript. No shared text, registered outcome, scientific configuration, construction or training code changes.

## Proposed claim corrections

| Proposed wording | Why / evidence | Boundary |
|---|---|---|
| Name the registered vulnerability as attacked/clean divided by its own arm/restart's sparsity-zero ratio. | All 900 saved rows reproduce this arithmetic; `full_readouts.py` states the denominator explicitly. | The primary paper text does not establish that exact arm-specific convention; no accusation of an original-author bug. |
| Say the weight readouts meet the registered scale-artifact rule rather than claiming absolute-error dominance by the penalty arm. | Both original weight-outcome labels and numerical intervals replay. FPD decrease0.415454677; interference decrease0.004108447; normalized vulnerability penalty-standard-0.042219866 and adversarial-penalty+0.016736397. | A registered decision label is distinct from a causal statement that scale alone explains robustness. |
| Preserve the registered companion diagnostics beside the weight outcomes. | Adversarial-minus-penalty fixed-energy interference is -0.0001391244 [-0.0002321500, -0.0000460987], while stored count is lower by 0.7846154 [0.5052517, 1.0639791]. Both come from the unchanged committed outcome file. | Different stored counts prevent isolating feature arrangement as the cause of the fixed-energy difference. |
| Show the absolute-error reversal alongside the score. | Attacked error means standard0.05516092, adversarial0.05396733, penalty0.05417244. Adversarial-penalty-0.0002051054, Welch95% interval[-0.0002456846,-0.0001645262]. | Across-restart summaries use 26 retained sparsities and 10 restart means; they do not model shared-seed covariance. |
| Distinguish absolute errors, attacked/clean, and further-normalized vulnerability. | First two favor adversarial in aggregate; the last favors penalty. Per-sparsity direction counts are also saved. | Directions at individual sparsities are not 26 independent significance tests. |
| Keep the effective count's limited interpretation. | Committed count differences are raw-0.7231753, rescaled-0.7239793, against stored-count difference-4.6923077. | No claim that fitted count equals a natural-feature inventory. |
| Keep continuous-amplitude detector context distinct from the binary theory. | Existing local account identifies different loss and Gaussian code-noise convention. | This handoff does not replay A2 or assert a new detector result. |

## Replay and source identity

Run from the repository root with its locked environment:

```sh
uv run python scripts/exact/week9_toy_wording_review/audit_toy_absolute_errors.py
```

No GPU, network, token, weights, arrays or new downloads are required. It reads the three already committed B8 JSON files and two B9 weight outcomes, checks every saved ratio and vulnerability, replays the registered weight decisions, then writes `toy_absolute_errors.json` and `toy_absolute_errors_by_sparsity.csv` here. It does not attack, evaluate a network or fit a model.

`source_pins.json` records 11 dependencies, including the normalizer implementation and protocol-description source. Every dependency is normalized only from CRLF to LF before hashing; a mismatch stops the replay. The data/arithmetic snapshot is `c5609eee` and these dependencies are byte-equivalent under that convention at current base `3003cc62`. This is an arithmetic/provenance audit, not independent validation of the measure definitions or the primary authors' unpublished implementation.

Validation claims are recorded in `validation.json`; the new task has a focused replay and standalone Ruff check. The full repository suite on this handoff branch passes: 672 passed, one skipped, eight subtests passed (222.60 seconds). The suite was run from the repository root; an initial invocation from the outer workspace was stopped after Git-dependent failures. `metric_provenance.txt` preserves the previous bounded source-reading conclusion. Owner review of claims is required before posting under README item 7. No commit or push is performed by this handoff preparation.
