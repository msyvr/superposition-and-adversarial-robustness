# Fixed within-network semantic-sharing test

Registered before this run; post-outcome relative to prior CL/NCL studies.

Question: inside one frozen NCL network, do more class-shared units give better clean classification, and do more class-selective units become preferable under Gaussian input corruption? This tests an operational unit-selectivity version of Project 1, not a causal theorem about ground-truth concepts.

Smallest test: the existing NCL checkpoint and cached training features; 64 high-purity and 64 low-purity nondead projector coordinates. No new backbone training, thresholds, widths, models, or selection search.

Selection uses FIT images only. Nondead means nonzero training standard deviation above 1e-6. For each coordinate select exactly the largest 7% of training activations with label-independent seeded tie breaking. Purity is the maximum class fraction in that set. Sort purity, break equal scores by coordinate index, and take bottom/top 64 disjoint coordinates. Zero ties may manufacture rank-selected activity; record their number and do not call rank prevalence actual firing prevalence.

Fit two clean probes using the existing 50-epoch AdamW procedure, training-only standardization and seed 20261023, identical for both subsets. Save selected coordinates, purity values, positive activation prevalence, probe weights and training histories. No matching by repeatedly refitting or choosing subsets after seeing clean accuracy.

Evaluate the remaining 45 validation images per class (4500 images), excluding the first five per class used in the earlier detailed logit diagnostic. These are previously used clean-validation images, not a new untouched test population. Noise sigma grid is [0, .04, .08, .12], eight shared noise directions per image, seed 20261024. Save actual projected features, original full-probe logits, and both subset-probe logits. Do not load official TEST data. Noise enters raw pixels, unclipped, before the complete native network.

Delta = high-purity error minus low-purity error. A reversal requires a positive simultaneous paired-image 95% lower bound at clean and a negative upper bound at a nonzero grid level. Bonferroni over four levels, 2000 within-class bootstrap draws. If either prerequisite fails, record no supported reversal. No searching further settings after failure. Accuracy matching is not assumed: clean advantage is directly measured, and if absent this comparison cannot establish the requested clean-advantage reversal.

Also record per-image drift/spread-only full-probe errors on this grid. Descriptive ablations use the mean of the same eight noise draws, so they are not prospective forecasts and their mean includes finite-sample spread. No causal attribution to ReLUs or monosemanticity follows.

Stopping decision: one completed run, saved-output independent recomputation, and integration in the existing derivations volume. A failed subset comparison does not erase the CL/NCL reversal or prove the absence of the general phenomenon.
