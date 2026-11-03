# X5: c=1-only quantitative scale forecast

This task applies the previously prepared diagonal-Gram prediction rule, without changing it using P5 outcomes. It is exact only for the fixed orthogonal-decoder coding problem described in the existing derivation notes; it is an approximation for the learned overcomplete tied SAE.

The rule is copied unchanged from the October 26 working package. ORIGINAL_PROTOCOL.md and ORIGINAL_RULE_DRAFT.md preserve its pre-existing scope, baseline applicability gate, 5% proposed forecast tolerance and failure stopping rule. Those tolerances are proposed conventions, not retroactively approved team rules. The operational configuration is [exact.week3_x5] in config.toml.

Input scope: only the c=1 activations and five fitted SAEs for epsilon=0 run0 layer4.1, clean inputs, lambda0.1. Do not read other-scale or matching-penalty fit results to modify this forecast. No new SAE fits are run by this task. Five P5 seeds are 1001–1005, explicitly recorded here; the earlier constructed-case seed table alone did not register their reuse for P5.

Status: rule committed before this task computes any real-data forecast. Large inputs remain private and outside Git. Numerical results, provenance, independent baseline-count verification and applicability failures will be added truthfully. A failed baseline gate means no applicable quantitative forecast is claimed and the formula is not repaired using target results.
