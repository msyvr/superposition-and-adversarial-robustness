# A1 proof and interpretation review

This is a self-review against the Week 1 assignment, supported by a separately implemented numerical verifier. It is not an external professor's review.

## Proof completeness

- The attack acts either before or after the fixed encoder; the derivation gives the correct normal vector in each space.
- The norm lower bound and explicit attaining perturbation are both supplied. Equality versus a strict detector is stated as an infimum issue.
- The unit-score and tied-score thresholds are converted consistently. The pair's midpoint radii are not confused with Section 14's zero-threshold alignment example.
- The tight-frame calculation derives M_i=sqrt(2/5) for the pentagon from the actual Gram matrix, not from n/m alone.
- Omitted features have no geometric M_i. Correct constant-absent outputs have infinite radius; present omitted targets are errors at zero perturbation.
- Both resource budgets are given explicitly. Equal amplitude is not incorrectly called equal energy.
- The state dependence is explicit; the all-present failure and 20 exact pentagon ties are retained. No positive uniform guarantee over binary states is asserted.

## Verification

The pair comparisons pass before the pentagon is evaluated. An independent tied-score replay checks all 488 finite-readout rows and the constant-output cases. Eighty independent constrained optimization problems reproduce the main table within 2.23e-16. All nonzero algebraic pentagon signs are checked with 60-digit arithmetic; exact zero is determined by rational coefficients, with a separate count proof in the notes.

## Paper relevance and stopping decision

A1 supplies the required worst-case comparison on the existing fixed codes. It distinguishes a geometry-dependent concept-space radius from a scale-dependent code-space radius and preserves the omitted concepts' errors. This is the exact-analysis input to the dispute plan, not evidence that either published measurement is scale-confounded in real networks.

Stop here for A1. Do not add trained models, Gaussian sweeps, SAE experiments or work assigned to the other tracks. The remaining delivery step outside the local artifacts is pasting the prepared section into the live Overleaf project. The Google research document is untouched.
