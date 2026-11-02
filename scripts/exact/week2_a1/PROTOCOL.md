# Week 2 A1: constructed cases

Prepared before the new constructed-case calculation on 26 October 2026.

## Question and connection

The exact-analysis track asks which readouts respond to a uniform scale change, an overlap reduction at fixed column norms, and dropping a stored column. This uses the existing Gram matrix and matched midpoint detector. It is not a comparison between training arms or a real-network SAE outcome.

## Base codes and unresolved source values

1. Five equal-norm columns in two dimensions, from the existing regular pentagon, total encoder energy 2, with each angle perturbed independently uniformly over [-10,+10] degrees. The perturbation seed is 2026102601; this is a convention fixed here before reading its outputs. The reference detector is unit-column matched direction with threshold half that column's norm, equivalent to tied threshold q_i/2.
2. The corrected standard-arm B1 model at S=.9, restart 1, file s29_r01.npz. Its documented source is the private Kaggle dataset edaraumamaheswar/iuha-toy-checkpoints; required SHA256 is 65293342321babcf6baff0c31bf4c7eaf4083f56b80667ac2fd9a17b3ec6599e. No substitute retraining is permitted.

The task list and full proposal do not explicitly state the constructed pentagon's Bernoulli presence probability. Before execution we fix p=.2, inherited from the earlier fixed-pentagon example, as an explicit new convention rather than an already registered mentor value. Trained-toy inputs retain the source's independent presence probability .1 and independent Uniform[0,1] amplitudes. These laws are different, and must not be conflated.

## Fixed interventions

- Base row, retained to make every change directly assessable.
- Scale all weights by .5. Scale midpoint readout thresholds with the weights; keep the detector rule unchanged.
- Rotate columns whose BASE norm is at least .5, preserving every column norm, holding unstored columns fixed. The perturbed pentagon is restored to the regular pentagon, which reaches the frame-potential lower bound at equal norms. For an unequal-norm toy code, use deterministic constrained-norm optimization and report a numerical optimum and gap to the frame-potential lower bound, not an unsupported global-optimum claim.
- Drop the weakest BASE stored column. Equal-norm ties use the first index within 1e-12 of the minimum. Keep the ambient n unchanged and predict absence for the dropped concept; do not silently remove its target from the loss.

The columns counted as stored for intervention selection are defined on the base, so halving a weight cannot cause a different intervention to be selected. The readout separately reports the threshold-based count after each change.

## Readouts and channels

FPD=E/m, E=sum_i ||w_i||^2. Raw interference is the ordered off-diagonal squared Gram sum divided by n(n-1). Fixed-energy interference divides that by (E/n)^2. M_i=G_ii/||G_i:||, undefined for exactly zero columns. Report the full per-feature M_i and the mean on nonzero base-stored columns remaining after each intervention, alongside target omissions.

Noise strengths are [.05,.1,.2,.4] times the BASE expected mean code norm; use the same absolute noise for all interventions. Compute that mean exactly by finite-state enumeration for the Bernoulli pentagon. For the trained code, use the B1 documented base reference norm (1.6828432474005643), which was measured on 102400 clean inputs; it is an estimate, not an analytic mean.

Pentagon error: exact finite-state Gaussian-tail sum, expected SUM of feature detection errors. No presence-frequency sweep. At sigma>0 no threshold-tie convention ambiguity remains. The dropped target's miss probability is retained.

Trained code: 100000 samples, deterministic data/noise seed 2026102602, common inputs and Gaussian noise across interventions; report the mean sum of per-feature errors and its Monte Carlo standard error across samples. The Week 2 statement refers to matched detection but does not itself specify its continuous-amplitude threshold. We explicitly retain the same matched-midpoint presence detector as the notes (threshold half column norm, not using the reconstruction bias), and report that it is a convention requiring mentor confirmation, not a claim of Bayes optimality. Tiny nonzero base-unstored columns retain finite readouts; exactly dropped columns output absence. The toy reconstruction error is not this binary presence error.

## Checks and stopping decision

Verify scale identities E'=.25E, I'=.0625I, fixed-energy and per-feature M unchanged; rotation energy and column norms unchanged; drop raw interference nonincreasing. Fixed-energy interference after dropping is computed and may increase: the proposal's claimed decrease is not a general identity.

Stop after these two base-code tables, per-feature outputs, independent replay and derivation. Do not run autoencoders (Week 3), an arm comparison, new training or a broader search. If the exact specified toy checkpoint cannot be accessed, finish the pentagon and generic executable code but label the toy results blocked rather than fabricated.
