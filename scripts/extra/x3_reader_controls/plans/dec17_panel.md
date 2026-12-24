# EXTRA · Independent source-dictionary and backbone replication

December 17, 2026. Local proposed specification. The registered X3 result and the post-hoc frozen-reader checks were seen before this draft. The fresh GPU pilot was pending when this specification was written. Exclude the original network from the primary generalization summary regardless of its pilot results.

## Question and units

Does the raw refitted effective count move upward when the source dictionary's mean squared cosine falls under the same norm-preserving tight-frame transformation? Separately, does the change exceed that seen after a Gram-preserving rotation matched for dictionary displacement? Both comparisons use the same original reconstruction as denominator.

Use the six pinned checkpoint identities in prospective_grid.json. Standard run 0 is the technical reproduction and development case. The other five backbones comprise two standard and three adversarially trained networks. Report the strata separately. The data and training seed identifiers overlap across strata. Do not treat the 36 source–reader pairs as 36 independent networks. No comparison between the two training recipes is causal here.

## Protocol to review before running

1. Extract clean layer4.1 activations in the C1 order (10,000 test images, 16 positions, 512 channels, fingerprint a903dedb0eb5cfd3). Verify each weight file against its pinned hash. Use one fixed GPU/runtime for the extension. Run the C1 model and preprocessing parity check before fitting. Rebuild the source dictionaries on this platform for the expanded study, including the development network. Keep the archived P5-based pilot separate.
2. Within each network, fit source dictionaries using seeds 1003, 1004, 1005, the pinned P5 count recipe, 2,048 atoms, 10,000 drawn rows and penalty 0.1. Save state hashes and firing masks. Exclude only atoms that never fire. Hold the codes fixed across transformations.
3. Use reconstruction, prescribed-norm tight frame, and matched orthogonal rotation. Use the exact solver tolerances and rotation construction in the pilot. Check feasible column norms, convergence, unchanged norms, decreased mean squared cosine, and rotation Gram and displacement tolerances before fitting readers. Report failures by network and source. Never substitute a new seed for a failed construction.
4. Fit each arm afresh with readers 1001 and 1002, matched initialization and row draws. Retain all atom totals, checksums, training length and loss diagnostics. Compare ranked mass, active count, and entropy. Reader atom indices are not aligned across independent fits, so individual identities require an alignment check.
5. For every pair report 100 × (frame − baseline) / baseline, 100 × (rotation − baseline) / baseline, and their difference. Compute equal-weight averages over readers within source, then sources within network. Show every network, the range, and the number with positive changes in each stratum. Report mixed signs explicitly. Use “consistent across held-out networks” only if all five network means are positive for the named contrast. Equality is not a rise. Incomplete panels have no overall conclusion. No group confidence interval from reader seeds.
6. Show all directions even if they oppose the original reading. If frame and rotation changes are similar, do not attribute the effect specifically to overlap. If the frame contrast persists, the spectrum, feature correlations and changed optimization remain alternative mechanisms.

The 108 reader fits and 18 source fits are an estimate for a targeted extension. This does not rerun the full X3 set of conditions, doubling, feature drop or TopK. Do not pool this with the original X3 or label it as an original registered result.
