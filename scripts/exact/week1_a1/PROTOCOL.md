# Week 1 A1: exact worst-case radii

Question: what are the per-concept unrestricted L2 radii of the fixed pair and pentagon versus their omission comparators, in concept space and code space, under the notes' two resource conventions?

Connection: Section 14 supplies the linear decision radius; Sections 16-19 supply antipodal/pentagon dictionaries and midpoint detectors. The four comparisons in the Week 1 task require midpoint thresholds, not the separate zero-threshold alignment example in Section 14.

Smallest useful calculation: reproduce the pair first; then tabulate five concepts for the pentagon and omission code at x=0 and x=e_i. These are the absent and isolated-present states used by the midpoint calculation. Also enumerate the 32 binary pentagon states as a finite audit of state dependence, without averaging them or selecting a frequency.

Definitions: encode h=W x. For a stored concept, use unit readout v_i=w_i/||w_i|| and strict prediction 1{v_i^T h > ||w_i||/2}. The equivalent tied score uses threshold ||w_i||^2/2. Hold labels fixed under an unrestricted real-valued perturbation in either R^n before encoding or R^m after encoding. A radius is the infimum budget reaching failure from a correct decision; boundary equality depends on the strict tie rule. Already wrong states have radius zero. Omitted concepts always output zero: radius infinity when absent, zero when present, M_i undefined. No clipping to binary or nonnegative input space.

Resources: equal amplitude sets every stored column norm to one in both codes. Equal energy fixes Frobenius energy to the latent width (pair=1, pentagon=2), so shared amplitudes are sqrt(m/n), retained mono amplitudes one. Omission stores indices 0,...,m-1. Thresholds scale with column norms.

Checks: the pair's stored-feature concept radius is 1/(2 sqrt(2)) under both budgets versus 1/2 for mono; code-space radius is 1/2 for both under equal amplitude, and 1/(2 sqrt(2)) versus 1/2 under equal energy. Check extremal perturbations, Gram/normalized-score equivalence, and exact pentagon threshold ties. An independent verifier solves minimum-norm boundary problems for the main table and replays all saved rows.

Stop: finish when the pair agrees, the full per-concept table and verification are saved, and the derivations are added to both existing PDFs and editable sources. No training, new sweep, data download, measure pilot or Track B/C/D work is part of A1. If reference pair numbers disagree, report the mismatch before extending.

Status: analytic specialization and numerical verification of a standard linear radius; no claim of new general adversarial-robustness theory or resolution of the published dispute.
