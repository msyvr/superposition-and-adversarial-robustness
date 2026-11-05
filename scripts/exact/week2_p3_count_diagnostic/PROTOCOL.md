# Fixed six-checkpoint P3 diagnostic panel

Purpose: explain the observed low-count regime, onset of the approximately40 plateau, and the two aggregate dips without tuning the registered P3 failure into a pass.

Fixed cases: sparsity indices0,4,5,6,7,29; restart1 only; original SAE seeds1001/1002. The completed index29 fits are reused, not retrained. Verify all six checkpoint SHA256 hashes against B1's manifest before starting. No claim that restart1 alone explains all ten restarts at a sparsity.

Use exactly the original raw-condition P3 input law and SAE implementation/settings. Fit only the ten missing dictionaries. Retain weights/biases. Evaluate original-versus-rerun counts, active support, mutual nearest antipodal matches and cosine<−.95 pairs, reconstruction and centered held-out FVU, source-column alignment and biases/norms. Use the same 10000 fitting and10000 held-out sample rules as the first diagnostic, changing only the checkpoint's true sparsity.

Add no checkpoint/seed/penalty/objective search. Near40 plus20 opposite/orthogonal pairs and low held-out FVU supports the signed-basis account in a case. If count differs but geometry/reconstruction suggest another mechanism, report it; do not force the same explanation. Aggregate dip sparsities were selected using old counts, so this is explanatory analysis, not prospective validation of the original result.

Stop after this panel and independent verification. A gap that restart1 cannot resolve is reported as such, not filled by claiming all300 dictionaries were inspected. No Git commit or push. All data/cache/output stays in the algoverse workspace on D.
