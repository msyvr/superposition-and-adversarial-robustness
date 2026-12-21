# Proposed full-epsilon measurement adapter — not execution-ready

This proposal integrates main through cb9188e, including the #115 fingerprint repair, with the adapter at a038451. The source candidate is c1b6aed. The proposed manifest records all eleven LF-normalized source hashes from that tree. The three changed hashes cover count.py, topk.py and config.toml. The comparison grid, measurement settings and accuracy rules are unchanged.

The proposed runtime comes from the two original zero-radius checks at d47550e. On an NVIDIA A100 80GB PCIe with TF32 off, Python 3.12.7, Torch 2.6.0+cu124 and torchvision 0.21.0+cu124, clean accuracy on the 10,000-image subset was 70.24% for ResNet-18 and 76.21% for ResNet-50. The layer4 hooks were checked on 100 images per architecture. No new radius, full fit or upload was tested in those checks.

## Paired fit integrity, December 21

For each count and TopK file, the adapter checks the nested fit identities and row counts, validates each transform against the declared condition and fresh reference, and recalculates the reported mean from the two fitted values. The same checks run before writing a result and when resuming from one. An extra TopK fit is invalid even when its seed and k already appear in the file. A mismatch stops the run for inspection. No measurement setting or stored outcome changes.

The adapter hash matches a038451. The proposed pins use the post-#115 sources. The zero-only preflights used the preceding adapter and do not validate full-fit memory or timing.

## Question, connection and stopping decision

Can the declared 26 fresh deepest-stage measurements be selected and resumed without reusing old namespaces, stale fitting recipes or old zero references? Project1 requires explicit resources and comparators before interpreting geometry/readouts; this adapter enforces that execution identity and does not test a detection or reconstruction-selection theorem.

The smallest useful test is an offline contract suite using the existing pinned inventory and fake Hub metadata. Stop at deterministic selection/reference/recipe/runtime/source and write-once contracts. Passing those tests is not GPU/runtime validation or proof that the scientific comparison is sufficient. No speculative fit or new analysis rule is included.

## What this proposal implements

- All26pinned checkpoints: RN18/RN50L2at0,.01,.03,.05,.1,.25,.5,1,3,5; RN18Linfat0,.5,1,2,4,8 in numerator-over255units. Decimal strings resolve to the inventory's exact filename labels; the pinned loader checks SHA/size before deserialization.
- Fresh disjoint `set_a_full_eps/{norm}/{arch}/eps_<exact-label>/layer4/` outputs. Nonzero-only jobs require a fresh same-series zero statistic with the same reviewed recipe/runtime. Neither reference lookup nor resume falls back to old `set_a_c6` records.
- Both measurements reuse the existing count/TopK functions without changes:10,000fixedimages,layer4,all490,000spatialrows,SAEseeds1001/1002,countdefaults and all3conditions,TopKk8/16/32in standardize/rescale for50epochs. The adapter has no row-sampling option.
- Dry-run default. Execution needs `--execute`, a reviewed manifest with exact source and registration commits/marker, complete LF-normalized source/config/subset pins, clean checkout, exact runtime, unchanged numerical defaults and explicit work storage. TF32is disabled. Child caches and temporary locations route to the explicit work directory; local Cstorage is refused.
- Resume compares source/registration/manifest/runtime/checkpoint/seed/config/stage/subset metadata and the exact fresh-zero record identity. Partial orphaned bundles fail before image/model work. Hub writes use a fresh parent-commit precondition and refuse existing paths; conflicts stop rather than overwrite or automatically retry.
- The December 14 accuracy policy reads published percentages from the pinned model-card text by exact checkpoint filename. All 20 L2 checkpoints and the five nonzero Linf checkpoints stop before feature extraction or fitting if the subset accuracy differs by more than one percentage point. An exactly one-point gap passes. The Linf zero alone has no published value and is reported without a gate. Nonfinite or out-of-range accuracy is rejected even for that exception. Saved stats must carry the same rechecked accuracy evidence; a complete old bundle cannot bypass the policy.

Fresh-zero **activation norms** set the rescaling target. Future analysis must separately normalize fitted readout scores by the fresh zero's fitted score; that analysis is deliberately not implemented here. Old four-point analyses/primaries remain untouched. No causal fraction, cross-series sign call or curvature classifier is added.

## Safe offline usage

From the repository root:

```sh
uv run python scripts/set_a/week9_full_epsilon_execution/measure.py --arch resnet18 --norm linf --epsilons 0.5
uv run pytest tests/test_week9_full_epsilon_execution.py
```

The first command prints the inventory without loading a model. The proposed runtime is recorded for review. The manifest has no registration commit, section marker or execution commit. The adapter rejects this status before loading any checkpoint.

## Remaining steps before measurement

1. Review the integrated code, exact runtime and the planned single-platform comparison. The source candidate can be identified independently of the subsequent commit that records its hashes.
2. Pin the separate full-series dated section after mentor approval and merge. Preserve all previously reported four-point analyses.
3. Confirm the final clean execution checkout, the merged registration and all eleven hashes. Use a separate approved execution manifest. The earlier hook and accuracy checks leave peak fitting memory and runtime open. Measure those on the registered zero models before expanding the grid.
4. Keep the original offline test records as historical evidence. The tests do not measure convergence or validate the remote upload path.

## December 14 policy validation scope

Question: can every published checkpoint accuracy be checked without a radius-label mismatch, and can a failed accuracy gate stop before any feature extraction or fit? This protects the declared model identity before interpreting its readouts; it does not test Project1's mathematical selection or noise theorem. The smallest useful test checks all 26 exact inventory filenames against the pinned card, both one-point boundaries, invalid percentages/source pins, saved-record evidence and fail-before-features ordering. Stop at these offline checks and the repository suite. No added-radius model is loaded or measured by these tests.
