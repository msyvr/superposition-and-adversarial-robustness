# Local P3 mismatch diagnostic — fixed before the rerun

Question: does the S=.9, restart-1 SAE return about 40 because it learns opposite pairs spanning the 20-dimensional code, rather than the known original feature columns? Is reconstruction poor instead?

Connection: this diagnoses why the current dispute-plan P3 effective count fails to track the toy's stored-column count. It does not change the original P3 threshold, SAE settings or failed outcome.

Smallest useful test: the verified existing checkpoint only; the original raw-condition seeds 1001 and 1002, dictionary size 200, unmodified count.py fit settings (lambda .1, Adam .001, batch128, max800, patience50, seeded10000 fitting rows). CPU one thread. Reconstruct P3's exact data generation: seed1000001, successive batches1024, amplitudes before presence in each batch, first10000 rows. Save learned dictionaries/biases. A separate10000-row reconstruction check uses seed2000001 and the same checkpoint/data law; it is diagnostic, not a new primary result.

Readouts: original-versus-rerun count, active atoms, train and held-out MSE/fraction-variance-unexplained, reconstruction-versus-sparsity loss, learned-atom pair cosines and mutual opposite matches, cross-pair orthogonality, maximum absolute alignment of each stored source column to a learned active atom, biases/norms, and agreement of independent NumPy forward/count calculations.

Interpretation: roughly40 active atoms forming20 mutual pairs with cosine below−.95, low held-out reconstruction error and weaker original-feature alignment would support the signed-basis explanation for this checkpoint. Poor reconstruction would leave optimization/implementation concerns open. These are diagnostic indicators, not a universal proof or a fitted hypothesis rescued through parameter search.

Stop after these two fits and their checks. No lambda sweep, extra checkpoint, added seeds, tuning toward the .9 gate, or Git commit/push. Existing code and the original failure remain unchanged. Version/platform differences from Mahesh's macOS run must be reported.
