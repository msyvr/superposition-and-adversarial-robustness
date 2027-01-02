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

## December 23 review additions for Part 2

These three helpers leave the frozen source and launch manifest above unchanged. They are for review. No registration or execution decision is contained in this branch.

### Proposed text for the dated section

Use the three series on the identical NCSA runtime above, with both TF32 switches off. Run all three zero-radius models first. Save their six records per series, timings and memory use. Before any nonzero model, record the exact labels to run in each series and the compute rationale, including any exclusions. Retain both endpoints of every analyzed series. Any missing endpoint or insufficient grid requires a dated decision before analysis. The earlier two classification checks do not substitute for those zero measurements.

Before reading each series' TopK outcome, apply the December 5 late-decline rule with [refit.py](refit.py). At k = 16 compute each seed's fractional training-loss drop from epoch 41 to 50. Compare the absolute difference between endpoint means with the mean within-radius absolute seed difference. A greater drop at zero pushes the slope upward. A greater drop at the highest radius pushes it downward. If the gap exceeds the spread and its direction could move the normalized slope interval across zero in either condition, refit both endpoints, both conditions, seeds 1001 and 1002, k = 16, 150 epochs on all rows. Report the check, original readings, repeated epoch 50 and epoch 150 separately. Keep the 50-epoch slope. Record the reason for no refit or a dated deviation if infeasible. The k grid for refits and the subset rule here await confirmation in Part 2.

### Operator notes

- [preflight.py](preflight.py) contains the code used for job 13371050, with three private paths replaced by environment variables and formatting normalized. The private launch file had SHA-256 `7febe7145f9e569baa6c6476b660112c97f6625a546f1246dd127f52a9c6f9a4`. Set ANCHOR_SOURCE to the 3836cd0 source export containing .archive_pin.json with source_commit and source_archive. Set ANCHOR_IMAGE_CACHE to the cropped image file and ANCHOR_CHECKPOINT_CACHE to the existing checkpoint cache. The Slurm wrapper ran the script once per architecture with --arch resnet18 and --arch resnet50, in offline mode with assertions enabled. The proposal in that export is the historical one. Use verify_freeze.py here for the offline check.
- Use a clean full-history checkout at the frozen source as FULL_EPS_SOURCE. Fetch origin/main with the merged dated section. Use the supplementary scripts from their separate reviewed revision. The execution manifest must retain the launch proposal's runtime, settings and pins, meet measure.py's registration checks, and add the four fields in [review_inputs.json](review_inputs.json) under execution_fields. All source digests use LF. This sidecar is separate from the original launch digest.
- [launch_reviewed.py](launch_reviewed.py) takes --manifest, --work, --receipt, --arch, --norm and one --epsilon file label. Inspect first. Only --execute calls the existing primary adapter, which can write to the Hub. Use an external scratch directory and the preflight image cache at WORK/imagenet_subset_uint8.pt. The digest is verified before launch, bound by the execution manifest digest in each unmodified primary record, and stated explicitly in a separate receipt naming the six paths. A receipt records intent. Check all six results for completion.
- For nonzeros also supply --selection and --snapshot (a local tree mirroring the result paths). The dated selection JSON contains manifest_sha256 (measure.digest of the parsed execution manifest), reference, decided_utc, series and zeros. Key the last two objects by resnet18/l2, resnet50/l2 and resnet18/linf. Each series lists authorized filename labels in grid order, including zero. A zero-only series has no slope. Each zeros entry contains seconds and records, mapping all six zero paths to measure.digest of their parsed JSON. The wrapper checks all three bundles before allowing a nonzero request. Human review establishes that the dated selection was recorded before the run.
- For refit.py give --manifest, --selection, --snapshot, --arch, --norm and a new --diagnostic path. The snapshot must include all files for the chosen grid. This first step only writes check data. Save and review it. If triggered, repeat with --execute, --work, a new --out folder and --decision pointing to JSON with status ENDPOINT_REFIT, reference and diagnostic_sha256 (measure.digest of the saved diagnostic). The check must still match the snapshot. Output is eight local JSON histories beside a decision record. Validate completeness before reporting. A partial directory is incomplete. There is no endpoint upload or overwrite of primary files.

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
