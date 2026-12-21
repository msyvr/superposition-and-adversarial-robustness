# Proposed full-epsilon measurement adapter — not execution-ready

AI-assisted implementation proposal, updated December 14, 2026. No registration, production source freeze, real checkpoint load, image extraction, fit or Hub upload has occurred in this task. Existing four-point runners, shared numerical helpers and results are unchanged. This folder does not classify or analyze a full series.

## Paired fit integrity, December 21

For each count and TopK file, the adapter checks the nested fit identities and row counts, validates each transform against the declared condition and fresh reference, and recalculates the reported mean from the two fitted values. The same checks run before writing a result and when resuming from one. An extra TopK fit is invalid even when its seed and k already appear in the file. A mismatch stops the run for inspection. No measurement setting or stored outcome changes.

The proposal records the new adapter hash only. Rebuild and review all source pins on the integrated checkout after the source revision. The existing zero-only preflights used the preceding adapter. They do not validate full-fit memory or timing.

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

The first command prints an inventory-only dry-run plan and needs no token,GPU,checkpoint or image. Do not turn `execution_manifest_PROPOSAL.json` into an approval by filling fields casually: its source/registration/runtime fields intentionally remain unset and its status is non-executable. The final source commit can only be named after code review, commit and real-runtime preflight. The manifest's proposed adapter hash must be refreshed after any code change.

## Remaining execution gates / limitations

1. The mentor approved the secondary full-series scope in Slack on December 13; the reviewed dated section and code-source/runtime freeze are still required. No unreviewed manifest is accepted by the execute gate.
2. Review/commit this adapter and freeze its actual source identity, then obtain real GPU/checkpoint/subset-order validation. The repaired NCSA runtime has completed the separate layer1.1 baseline, but that does not establish ImageNet adapter readiness. NCSA's A10080GBPCIe/Torch2.6.0+cu124 remains the proposed platform for this adapter.
3. Pin exact GPU,Torch,torchvision and Python for all measurements. Actual host/GPUmemory and elapsed time need a bounded resource check. Raw deepest-stage activation storage is roughly0.935GiB(RN18) or3.738GiB(RN50), before copies and fitting state.
4. The mentor specified the 25-checkpoint accuracy gate on December 13 in #104. Its implementation and frozen manifest still need code review. The one-point margin is the inherited week 7 convention, not a statistical confidence bound; no scientific fit settings or reference choices change.
5. Offline contracts have not exercised a real model load, preprocessing, extraction, fitting, upload, or real Hub conflict. Exact test-suite scope is recorded in `offline_validation.json`; no real-runtime success is claimed. Frozen measurements can still have optimization/convergence limitations; a recipe guard does not establish scientific validity.

Teammate X3 code, branches and shared Overleaf are outside this task and remain untouched. The earlier proposal is published as draft #104; new updates require the owner's claim check before posting. No full-epsilon production submission has been made.

## December 14 policy validation scope

Question: can every published checkpoint accuracy be checked without a radius-label mismatch, and can a failed accuracy gate stop before any feature extraction or fit? This protects the declared model identity before interpreting its readouts; it does not test Project1's mathematical selection or noise theorem. The smallest useful test checks all 26 exact inventory filenames against the pinned card, both one-point boundaries, invalid percentages/source pins, saved-record evidence and fail-before-features ordering. Stop at these offline checks and the repository suite. No added-radius model is loaded or measured by these tests.
