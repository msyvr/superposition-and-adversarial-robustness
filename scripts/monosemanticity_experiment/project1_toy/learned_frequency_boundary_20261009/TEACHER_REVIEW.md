# Review: proof, interpretation and stopping

The finite-state Gaussian formula is reused, not newly discovered. Independent positive-noise computations and raw replay pass, but the original all-noise numerical gate fails at threshold ties. This failure is retained and cannot be relabeled a full pass. Clean risk ranges remain a numerical sensitivity diagnostic, not a proof of the exact sign at arbitrary floating-point ties.

The local objective min(detector loss, constant loss) can mask gradients. Scalar recalibration can activate previously ignored heads and move to a different branch. Consequently the original local convergence flag is insufficient for the final calibrated model. Only 7/18 final gradients meet1e-5; some stationary points are flat plateaus. The six-frequency robust training-selection objective is unmet.

The new high-noise limit uses finite fixed thresholds, nonzero unit heads, isotropic Gaussian code noise and three prior-optimal constant mono outputs. Each threshold head tends to error1/2 for either label; constants stay at min(p,1-p). Summing proves the stated limit. Continuity for positive noise plus a negative risk gap at some positive noise implies an eventual crossing for p!=.5. It says nothing about finite-noise location, optimized geometry, or a detector allowed to change with noise. These qualifications are essential.

Paper-critical conclusion: learned-code reversals are real for the tested finite-noise curves, but this batch does not close the joint-optimization gap. Do not call it an optimized phase diagram or a new real-model result. Stop the registered batch; do not hide its numerical/optimization failures behind15/18 reversals.


## Recovery review

The recovery directly addresses the named failure, with no scientific setting expansion. It removes constant-loss gradient masking, calibrates before geometry fitting, and iterates calibration/joint fitting until both local gradient and calibration gain pass. 18/18 pass;15 reversals persist. This closes the post-calibration stationarity problem but not nonconvex global optimization. No seed selection; all18 outcomes retained. Independent positive-noise replay passes; zero-noise arithmetic sensitivity persists and is reported separately with unfavorable-tie envelopes. No new theory is claimed beyond the preceding limit. Six p values support a coarse phase map, not precisely located training-frequency boundaries. Stop; transfer to a visual encoder is a separate next experiment, not silently established here.
