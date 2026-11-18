# Week 6 A3: comparison rule and X6 input for review

From my agent: prepared for Indranil on November 17, 2026. Proposal for Monica and the package owners, not an approved rule or a prospective registration of already-seen results. Mahesh commits the reviewed combined section on November 21 or 22.

## Three specified comparisons

1. Task: CIFAR-10 ResNet-50 L2 (epsilon 0, 0.25, 0.5, 1) versus ImageNet ResNet-50 L2 (0, 1, 3, 5).
2. Capacity: ImageNet ResNet-18 L2 versus ImageNet ResNet-50 L2 (both 0, 1, 3, 5).
3. Attack: ImageNet ResNet-18 Linf (0, 1, 4, 8 / 255) versus its L2 series. Matching by clean accuracy is the plan's convention, not equal threat-set size.

Read the count raw and globally rescaled; TopK standardized and globally rescaled, k=16. Keep the same pinned sampling, SAE recipe and recorded metadata within each series. Run the late-decline review before finalizing each TopK outcome. No extra fit is licensed here.

## Rule proposed for sign calls

Use the registered within-series least-squares normalized slope and its 95 percent t interval. A series has a supported positive sign only if the whole interval is above zero, a supported negative sign only if below zero, and an unresolved sign otherwise. For each prespecified pair, measure and condition, call an opposite supported direction only if both intervals exclude zero on opposite sides. Call matching supported directions only if both exclude zero on the same side. If either includes zero, the sign comparison is unresolved, not evidence of equality. Report both conditions; do not select the favorable one.

These are separate directional descriptions, not a direct test of the slope difference, equivalence or a familywise 95 percent guarantee. Report all twelve pair/measure/condition calls and their constituent intervals; no pooled “at least one significant” discovery claim. Raw slope magnitudes across different epsilon units are not compared. One checkpoint per radius cannot estimate between-training-seed uncertainty.

## Inherited count predictions and chronology

Retain the November 7 account: the more complex task moves the count response toward a fall at fixed capacity, and the larger network moves it toward a rise at fixed task. No directional prediction for TopK or the attack comparison. These are qualitative extrapolations of Bereska et al.'s complexity/capacity account. A shift can occur without crossing zero, so absence of opposite supported signs is not itself falsification of the qualitative movement prediction. Report that limitation rather than inventing a second threshold after observing results.

ResNet-50 and ImageNet ResNet-18 L2 records and classifications have already been seen. #78's dated section discloses the ResNet-18 chronology and post-observation no-refit decision. This proposed rule is not prospective for that comparison. It must be reviewed and committed before remaining unseen series; do not change it to favor observed signs.

## X6 predictions from the toy findings

Question: do the effective count and sparse reconstruction agree with the previously measured class-purity contrast of Zhang et al.'s released CL/NCL CIFAR-100 projected features? No new model training. Both measures, raw/rescaled/standardized, two SAE seeds per fit; global reference is CL mean norm. Known purity values (CL 0.010, NCL 0.115) are data already seen, not a prospective validation outcome.

Prediction table for review:

| Readout | Prediction before measurement | Reason and limitation |
| --- | --- | --- |
| TopK, standardized and rescaled | NCL has lower error than CL, as a conditional empirical bridge hypothesis. | Tests whether higher class purity corresponds to easier sparse reconstruction. Purity does not mathematically imply it. Report each condition and both paired SAE seeds. |
| TopK, raw | Report the direction; no separate directional prediction. | Pure scale can affect finite-budget optimizer bias updates even when the ideal objective is invariant. |
| Effective count, all conditions | No justified directional prediction; report NCL minus CL and survival of the raw difference after rescaling. | P3's signed-coordinate saturation and constructed-case failures invalidate deducing lower count from higher purity. A count direction would require an additional rationale reviewed before fitting. |

The existing toy work predicts the scale correspondence of objectives and cautions about finite optimization; it does not equate class purity, feature inventory and dataset-wide activity breadth. Two SAE seeds quantify fitting variation only. No population interval or equivalence claim from one CL/NCL checkpoint pair.

Before X6 runs, pin the released checkpoint hashes, exact projected-feature hook, sample indices, pipeline commit, SAE seeds and settings. Owner review of these pins is required; this document does not silently fill missing execution choices. Fixed scope: measure the existing pair once under the reviewed recipe; no search for layers or settings to obtain a desired sign.

## Before travel

Indranil can supply the comparison and X6 inputs now; Mahesh owns the combined dated section. Proposed allocation is Indranil for X6 after returning and a separately confirmed owner for the comparison. No commitment is made on another person's behalf. Option B is the economical preference if the team agrees: prioritize X3 and the attack comparison; make V conditional on its bound/threat-model feasibility check, and X4 conditional on compute. This is a preference for review, not a change to the plan.
