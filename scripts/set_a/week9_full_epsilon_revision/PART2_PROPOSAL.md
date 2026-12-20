# Part 2 proposal: full-epsilon ImageNet extension

Prepared December 11, 2026. AI-assisted working text for owner and mentor
review. **This is not an addition to docs/prereg.md, a registration, or
authorization to measure. Set the actual date when the reviewed text is
committed; do not backdate it.**

**December 12 amendment after inspecting PR96:** four Linf points (0, 1, 4,
8 over255) are now measured and reported. Their count, TopK, norm and
accuracy values were read in this audit. The six-point extension is no
longer proposed as a wholly unseen primary; it is a separate secondary
analysis. Preserve the four-point Z2/Z3 analyses under PR91, currently
reported in PR96 and still under review at this handoff. The December6 historical proposal
is unchanged. The new inventory amendment records this chronology.

## Proposed scientific scope

Keep the already committed four-point ImageNet L2 analyses and their primary
status unchanged. Measure two complete fresh L2 series, ResNet-18 and
ResNet-50, at epsilon = 0, 0.01, 0.03, 0.05, 0.1, 0.25, 0.5, 1, 3, 5.
Analyze these ten-point series separately as secondary analyses. Every value
within a fresh series, including all four original radii, comes from its
fixed extension platform and runtime. Do not splice fresh small-radius fits
into committed anchor fits.

Measure the six-point ResNet-18 Linf series at epsilon = 0, 0.5, 1, 2, 4, 8
over 255. Its complete within-series linear analysis is proposed as that
series' separate secondary analysis. Keep PR91's four-point comparison
subset, 0, 1, 4, 8 over255, separate; do not replace it with the denser grid
after seeing results. Four points have already been reported in PR96.
Do not describe the six-point family as wholly unseen. The remaining two
points' seen-data status still requires confirmation.

This preferred design has 26 fresh checkpoint measurements. The proposed
new-zero-plus-additions fallback is not selected by this text. If compute
prevents the preferred design, obtain and record a separate decision before
execution; do not silently mix platforms or switch normalizers.

## Inputs and measurement settings retained

Use the 26 checkpoint filenames, sizes and SHA-256 values in the adjacent
`checkpoint_inventory.csv` and `manifest.json`. All 26 are fresh measurements
under the preferred design, including the original-radius checkpoints.
That manifest is an inventory proposal, not evidence that future reference
files already exist. Preserve the pinned ImageNet revision
`49e2ee26f3810fb5a7536bbf732a7b07389a47b5`, original ordered 10,000-image
validation subset (ten images per class, selection seed 2001), preprocessing
and layer4 extraction. Preserve full 490,000 activation rows; no new row
subsample is introduced.

Use SAE seeds 1001 and 1002. Count uses code penalty 0.1, expansion 4,
learning rate 0.001, batch 128, maximum 800 epochs and patience 50, fitting
the original 10,000 rows and scoring all rows. Its raw and globally rescaled
conditions retain their roles; standardization is supplementary. TopK uses
expansion 8, batch 4096, learning rate 0.0005, all 50 epochs, no early stop,
AuxK 512 and coefficient 1.0. Standardized versus rescaled TopK at k=16 is
primary; k=8 and 32 are sensitivity readings. Preserve all epoch histories.
TF32 remains off. No scientific fit is authorized until exact execution
source, GPU model, runtime and library versions are reviewed and pinned.

## References and normalization

Each fresh series uses its own fresh epsilon-zero activation mean-row norm
to construct the global rescale. Each P and G score series is separately
divided by its own fresh epsilon-zero fitted score, after the declared
two-SAE-seed aggregation. These are two different references: an activation
norm constructs the input control; a fitted score normalizes the analysis.
Do not substitute one for the other or borrow another architecture/norm
family's reference.

Pin the generated fresh-zero records, values, output paths and hashes before
using them in nonzero-radius jobs or analysis. The proposal names distinct
activation-reference and fitted-zero outputs; they are not yet existing
results. Old/new zero comparisons report paired same-seed differences,
absolute difference of two-seed means and both between-seed spreads. These
are diagnostics only. The old-seed-spread cutoff is withdrawn: it cannot
select which reference a measure uses and is not an equivalence test.

## Analysis and convergence

Retain ordinary least-squares P, G and per-network P-G slopes against epsilon
including zero, and the planned natural-log epsilon analyses excluding zero
from the fit but retaining zero-score normalization. Linear L2 uses n=10,
df=8; log L2 n=9, df=7. Linear Linf uses n=6, df=4; log Linf n=5, df=3.
Use the planned 95% t summaries and disclose that released networks across
radii are not independent training-seed replication. Two SAE seeds do not
provide that replication. Preserve the separately registered sign-call
rule and all seen-data chronology.

At the six added small L2 radii, the count is descriptive: do not claim that
two SAE seeds resolve its curvature. **Scope proposed here for review:**
show TopK shape descriptively, with all prespecified k values and conditions;
do not claim a confirmatory curvature test from differences between linear
and log slopes. Any formal curvature estimand, contrasts and decision rule
would need a separate prospective specification before values are read.
This avoids manufacturing a new statistical threshold during execution.

Use PR91's merged endpoint late-decline rule before reading each fresh
series' TopK outcome, including the secondary ten-point L2 analyses:
refit the lowest and highest epsilon for 150 epochs
only if (i) their epoch-41-to-50 declines differ by more than SAE-seed spread
and (ii) the direction could move R_P's or R_G's interval across zero.
Otherwise report the diagnostic and reason for no refit. Keep k=16 primary;
report sensitivity readings without selecting a favorable k or treating
their seeds as network replicates. Do not invent an automatic numerical
cutoff for the rule's second condition.

## Data seen and items required before committing

Already seen: the original four-point L2 series, their classifications,
mean norms and convergence diagnostics; the public checkpoint inventory;
the zero-refit/platform discussion in PR88; and the December 11 workshop
reviews and saved-data audits. The latter do not measure additional ImageNet
radii. PR96 at `a24dfee2384859164898c405f1785cd0d256f66e` now reports
the four-point Linf series. This audit read the CSV and pinned 24 underlying
records at Hub revision `19936db9d2855502405ede4d7978dd7bf05fd4c6`, including
all count conditions, TopK k=8/16/32 in both conditions, mean norms and
accuracies at 0, 1, 4, 8 over255. This agent has run no new-radius fits
and has not extracted X6 data.

**Author confirmation required, not filled by inference:** identify whether
any author has inspected values at the remaining Linf points (0.5 and2
over255) or added L2 radii, and identify what was seen and when. Record
other authors' chronology rather than inferring it from this audit. The
known four-point disclosure above already rules out calling the complete
six-point family wholly unseen. A dated section cannot make seen data unseen.

Before committing the reviewed section, attach the exact execution-source
commit and hashed launch manifest, the fixed GPU/runtime and library
versions, explicit fresh-zero reference output paths, and the team's
seen-data disclosure. Obtain mentor approval for the scope above, including
the descriptive shape restriction. No placeholder or review flag is an
approval. Stop at the fixed grid, retain failed/missing fits explicitly,
and do not stop early on favorable signs or alter the design automatically.
