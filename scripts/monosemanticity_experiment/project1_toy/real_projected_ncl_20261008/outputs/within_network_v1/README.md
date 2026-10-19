# Fixed within-network sharing test: completed, no reversal

Question: does the shared subset win on clean data and lose under corruption?

Result: **No supported reversal.** The selective subset wins already on clean data and at all three corrupted conditions. Equal subset size did not equalize retained task information. This does not solve the mono-versus-poly real-model phase boundary.

| Pixel noise sigma | Shared-unit error | Selective-unit error | Selective minus shared (points) |
|---:|---:|---:|---:|
| 0.00 | 79.0444% | 62.3333% | -16.7111 |
| 0.04 | 81.8667% | 68.1139% | -13.7528 |
| 0.08 | 89.6056% | 81.1056% | -8.5000 |
| 0.12 | 93.9139% | 88.8278% | -5.0861 |

The fixed test used one existing NCL network, 64 units per subset, training-only selection, identical clean probe training, and 4500 validation images with eight paired noise draws. Majority-class purity is a proxy, not ground-truth monosemanticity. 11 shared and 55 selective units have zero cutoffs for the 7% rank selection, a material measurement limitation. No further subset or threshold search was performed.

`results.json` is the original cluster output. `selection.npz` includes selections and training/evaluation IDs. `native_features.npz` and `logits.npz` preserve every evaluated activation and score. Subdirectories contain probes and histories. `bootstrap.npz` contains all conditional paired-image draws. `independent_verification.json` recomputes the risks, selection rule, draws, confidence bounds and failed criterion, with descriptive drift/spread calculations. Those are not prospective predictions or causal decompositions. The original job log is ../logs/within-network-11215821.out.

The reviewed toy boundary remains valid within its assumptions: two independent Bernoulli concepts, weights (1,1/2), an energy-one scalar encoder, tied ReLU reconstruction, fixed clean geometry and biases, and scalar Gaussian code noise. Its local crossing is sigma ~ 1.983558479*(p_c-p)^(3/2), p_c=(3-sqrt(5))/2. This has not been quantitatively established in a native image model.

Full context and comparison appear in Section 8.41 of the updated derivations PDF and local editable volume2.tex. The original outcomes and Claude files remain unchanged.
