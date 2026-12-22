# Full-ε ImageNet measurement adapter

## Part 2 review freeze, December 22, 2026

Use source commit `3836cd02054e6c783c8a4d6cf63bdc97c7ef4764` for the
registration. The [launch manifest](launch_manifest.json) pins the
26-checkpoint plan, the settings with all eleven source fingerprints and
the [NCSA preflight](preflight_13371050.json). Its SHA-256 with LF line endings is
`4a563710777a0023b046c8dbf57d8f330790c4d2c6d688e679d9c4ae4a954f1b`.

Run `python scripts/set_a/week9_full_epsilon_execution/verify_freeze.py`
from the repository root at this review revision. The check requires no
model downloads. It compares all 26 model entries with the pinned loader
and checks the 25 published accuracies are available. Only ResNet-18
ℓ∞ zero has no published accuracy gate.

NCSA job 13371050 verified both previously measured ℓ₂ zero checkpoints
at the frozen commit on an NVIDIA A100 80GB PCIe with TF32 off, Python
3.12.7, Torch 2.6.0+cu124 and torchvision 0.21.0+cu124. Both top-1
checks used the same 10,000 images. Layer4 hooks used 100 images each.

| Architecture | Measured | Published | Difference in percentage points | Hook shape |
| --- | ---: | ---: | ---: | --- |
| ResNet-18 | 70.24% | 69.79% | +0.45 | 100 × 512 × 49 |
| ResNet-50 | 76.21% | 75.80% | +0.41 | 100 × 2048 × 49 |

The freeze identifies the input to review. Execution still needs the
merged dated section and a separate approved execution manifest linking
the frozen source and that registration. The diagnostic used no
additional radii, fits or Hub writes. Peak fitting memory and timing
remain open. Check these on the fresh registered zeros before expanding.
Earlier references to proposal revisions in this folder are historical.

## Paired fit integrity, December 21

For each count and TopK file, the adapter checks the nested fit identities and row counts, validates each transform against the declared condition and fresh reference, and recalculates the reported mean from the two fitted values. The same checks run before writing a result and when resuming from one. An extra TopK fit is invalid even when its seed and k already appear in the file. A mismatch stops the run for inspection. No measurement setting or stored outcome changes.

The adapter hash matches a038451. The proposed pins use the post-#115 sources. The December 22 preflight supersedes the earlier zero-only compatibility checks.

## Question, connection and stopping decision

Can the declared 26 fresh deepest-stage measurements be selected and resumed without reusing old namespaces, stale fitting recipes or old zero references? Project1 requires explicit resources and comparators before interpreting geometry/readouts; this adapter enforces that execution identity and does not test a detection or reconstruction-selection theorem.

The smallest useful test is an offline contract suite using the existing pinned inventory and fake Hub metadata. Stop at deterministic selection/reference/recipe/runtime/source and write-once contracts. Passing those tests is not GPU/runtime validation or proof that the scientific comparison is sufficient. No speculative fit or new analysis rule is included.

## What this proposal implements

- All26pinned checkpoints: RN18/RN50L2at0,.01,.03,.05,.1,.25,.5,1,3,5; RN18Linfat0,.5,1,2,4,8 in numerator-over255units. Decimal strings resolve to the inventory's exact filename labels; the pinned loader checks SHA/size before deserialization.
- Fresh disjoint `set_a_full_eps/{norm}/{arch}/eps_<exact-label>/layer4/` outputs. Nonzero-only jobs require a fresh same-series zero statistic with the same reviewed recipe/runtime. Neither reference lookup nor resume falls back to old `set_a_c6` records.
- Both measurements reuse the existing count/TopK functions without changes:10,000fixedimages,layer4,all490,000spatialrows,SAEseeds1001/1002,countdefaults and all3conditions,TopKk8/16/32in standardize/rescale for50epochs. The adapter has no row-sampling option.
- Dry-run default. Execution needs `--execute`, a reviewed manifest with exact source and registration commits/marker, complete LF-normalized source/config/subset pins, clean checkout, exact runtime, unchanged numerical defaults and explicit work storage. TF32 is disabled. Child caches and temporary locations route to the explicit work directory; local C: storage is refused.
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
