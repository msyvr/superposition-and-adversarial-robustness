# Free geometry, sufficient width: registered before runs

Question: with n5 and m5 or m6, does optimizing the same detection risk choose orthogonal or overlapping concept directions? No prescribed mono/pentagon target, no orthogonality penalty. This first stage trains a linear toy encoder from known binary concepts, not a pixel CNN.

Keep equal column norm a=sqrt(2/5), Frobenius energy2, all5 concepts, tied unit-direction heads and fixed midpoint a/2. Only directions are learned; omissions, unequal column energy and threshold fitting are excluded. This isolates geometric choice and does not claim fully unconstrained architecture selection.

Training distribution p=.2, Gaussian code noise sigma=.1, exact enumeration32states and Gaussian CDF risk. Nonzero training noise supplies a smooth, noise-aware objective; geometry is not trained separately at each evaluation p/noise. Three independent standard normal starts seeds20261050/51/52 in each dimension, normalized per column. Float64 gradients; L-BFGS-B max1000,ftol1e-13,gtol1e-9,maxls50. No restarts or winning-seed selection. Save every final matrix, initial matrix, gradient, trace and optimizer status. Local stationarity check: tangent gradient max<=1e-5, plus optimizer success. No global optimum claim.

Freeze all learned matrices and training outcomes before test simulation. Evaluation frequency .05:.025:.80, noise .025:.025:1.5. Compare with all-concept orthogonal code at equal energy; independent simulation10000 samples/frequency, seed20261053, six-dimensional noise shared and truncated for m5. Save raw states/noise. All5 error counts. Exact formula black equality contour, simulated color risk gap. Report roots/no roots and rank, normalized overlaps, energy, clean/train risk. Stop after six matrices and verification; lack of orthogonal solution or crossing is not a reason to add settings.

These are local learned toy codes under fixed column norm, midpoint heads and one noise-aware training condition. Additional m6 coordinate can genuinely be used, unlike padding. No natural semantic/CNN geometry, universal mono advantage, optimal decoder, dataset-transfer or novelty claim.
