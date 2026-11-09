# Optional A4 prediction addition — PREPARED, NOT REGISTERED

Prepared 26 October 2026. The real P5 baseline artifacts are not supplied and the owner has not confirmed whether other-scale P5 runs/results already exist. This text cannot be described as an operationally registered prospective prediction until those conditions are checked and the rule plus baseline predictions are committed before the target-scale results are inspected. Do not edit any frozen proposal copy to insert it retroactively.

## Rule to register if still prospective

Use the five declared c=1 SAE fits on the specified standard set-(b) model, deepest layer, clean-input rows. Supply the exact rows, tied encoder weights and biases for each seed; record model, row-draw and SAE seeds plus all SHA256 hashes. No other-scale data are used to choose or modify the formula.

For each fixed decoder column d_j (the transpose of the baseline encoder row), compute q_j=||d_j||² and a_rj=d_j^T x_r/q_j from the baseline input rows. With d input channels, K atoms and the published mean-MSE + lambda*mean-L1 loss, set theta_j=lambda*d/(2*K*q_j), lambda=.1. Predict the code at scale c as max(c*a_rj-theta_j,0); zero columns predict zero activation. Compute mean positive activation per atom, normalize those masses to shares, and take exp(entropy). Repeat for c=.5,1,2,4, without re-estimating the dictionary or fitting to target outcomes.

This is exact for fixed orthogonal-decoder nonnegative sparse coding. For real overcomplete learned tied SAEs it is explicitly the diagonal-Gram approximation, not an exact claim about their training optimum. The baseline bias is used to compute the actual c=1 SAE count; the rule does not claim to know future learned biases. Report a Gram off-diagonal diagnostic and K/d.

## Proposed applicability and forecast tolerances

These are added conventions, not already approved mentor settings:

- Baseline gate: every c=1 seed's surrogate effective count must be within 5% of that supplied SAE's actual effective count. If not, retain and report failure; do not make an applicable-forecast claim or alter the rule using target results.
- Quantitative gate: at each c=.5,2,4, the relative difference between the five-seed actual mean count and the five-seed precommitted predicted mean count is at most 5%. All three must pass. Report individual and paired-seed differences and uncertainty even when the gate fails.
- These tolerances do not replace P5's existing 5% scale-versus-penalty equivalence test, its count-change Welch interval, or its TopK control.
- If the total predicted latent mass is zero, report an undefined count and failed applicability rather than inventing a count of zero/one.

Commit the rule, settings and code first. Then run the c=1-only prediction job, commit its five-seed numerical prediction JSON and input hashes, and only then allow the target scales to be fitted/scored. If target results have already been observed, this may be a retrospective check, or a forecast for an explicitly fresh held-out run only if the team authorizes and preregisters that new run. No extra run is authorized by this draft itself.

## Not a general direction theorem

The exact reference law admits invariant and decreasing effective counts; the examples and proofs are in derivation.tex. Therefore the proposal's registered empirical expectation that the P5 count rises with c remains a testable hypothesis. It must not be relabelled a theorem or silently revised on the basis of these examples.
