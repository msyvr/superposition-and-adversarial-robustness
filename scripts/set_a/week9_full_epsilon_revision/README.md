# Full-epsilon Part 2 handoff

AI-assisted proposal prepared December 12, 2026, for author and mentor review.
This is **not registered and does not authorize measurements**. It supplies
Indranil's material for the combined dated-section PR Mahesh owns. His branch,
`docs/prereg.md`, scientific code, configuration and shared Overleaf are unchanged.

## Files to use

- `PART2_PROPOSAL.md`: proposed scope, settings, normalization, analysis,
  convergence rule, Data seen disclosure and items requiring decisions.
- `checkpoint_inventory.csv`: all 26 checkpoint paths, exact units, pinned Hub
  revision, sizes and SHA-256 values.
- `manifest.json`: machine-readable design and source/input provenance.
- `validate.py` and `validation.json`: offline identity and consistency checks.

## Scientific changes from the historical proposal

1. Prefer **26 fresh measurements**: ten points for each L2 architecture and
   six for L-infinity ResNet-18. Every point in a series uses one fixed GPU
   type/runtime, including its own freshly measured zero. Do not splice old
   anchor fits into fresh small-radius fits. The 14 added-radius checkpoints
   retain their exact identities; the other 12 points are fresh remeasurements.
2. Keep the original four-point L2 primaries and PR91's four-point comparison
   analyses unchanged. The fresh full-series analyses are separate secondary
   analyses. Their k=16 TopK setting remains primary within that analysis.
3. PR96 at `a24dfee` already reports L-infinity points 0, 1, 4 and 8 over 255.
   This audit inspected their metrics and 24 underlying records. The complete
   six-point family cannot be called wholly unseen. Other authors must disclose
   any added-radius values they have seen; unconfirmed does not mean unseen.
4. The old seed-spread cutoff is withdrawn. Separate the fresh activation norm
   used to construct G from the fresh fitted zero used to normalize each score.
   Old/new-zero differences are diagnostics, not a reference-selection test.
5. Count shape at the six small L2 radii is descriptive. TopK shape is proposed
   as descriptive too; linear/log slopes do not create a confirmatory curvature
   test. A formal curvature test would need a reviewed prospective definition.

The old merged PR88 proposal remains a historical record. The new inventory's
`historical_inventory_role` retains its former labels solely for provenance;
`new_measurement_in_extension=true` now applies to all 26 points in the preferred
fresh design. It is not an execution flag or approval.

## Remaining gates before actual registration/execution

- Mentor approval of scope and analysis; actual dated commit, never backdating.
- Whole-team Data seen disclosure, including the remaining added radii.
- Reviewed execution source and pinned GPU/runtime/library versions.
- Exact fresh-zero result paths and subsequently measured reference values/hashes.

The execution source and runtime are deliberately null in this handoff. Historical
source pins are not a claim that the future extension runner is ready or reviewed.
No model weights, images or activations are included or loaded.

## Offline check

From the repository root:

```sh
uv run python scripts/set_a/week9_full_epsilon_revision/validate.py
```

This verifies all 26 checkpoint identities against merged PR88, the historical
Git-source pins and subset, unchanged numerical settings, CSV/JSON agreement,
fresh-reference roles, secondary labels and known L-infinity chronology. It
does not test checkpoint contents, the real runtime, training, or measurement.
