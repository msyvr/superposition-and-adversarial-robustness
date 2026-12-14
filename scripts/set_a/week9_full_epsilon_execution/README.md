# Proposed full-epsilon measurement adapter — not execution-ready

AI-assisted local implementation proposal, December13,2026. No registration, production source freeze, real checkpoint load, image extraction, fit or Hub upload has occurred in this task. Existing four-point runners, shared numerical helpers and results are unchanged. This folder does not classify or analyze a full series.

## Question, connection and stopping decision

Can the declared26fresh deepest-stage measurements be selected and resumed without reusing old namespaces, stale fitting recipes or old zero references? Project1 requires explicit resources and comparators before interpreting geometry/readouts; this adapter enforces that execution identity and does not test a detection or reconstruction-selection theorem.

The smallest useful test is an offline contract suite using the existing pinned inventory and fake Hub metadata. Stop at deterministic selection/reference/recipe/runtime/source and write-once contracts. Passing those tests is not GPU/runtime validation or proof that the scientific comparison is sufficient. No speculative fit or new analysis rule is included.

## What this proposal implements

- All26pinned checkpoints: RN18/RN50L2at0,.01,.03,.05,.1,.25,.5,1,3,5; RN18Linfat0,.5,1,2,4,8 in numerator-over255units. Decimal strings resolve to the inventory's exact filename labels; the pinned loader checks SHA/size before deserialization.
- Fresh disjoint `set_a_full_eps/{norm}/{arch}/eps_<exact-label>/layer4/` outputs. Nonzero-only jobs require a fresh same-series zero statistic with the same reviewed recipe/runtime. Neither reference lookup nor resume falls back to old `set_a_c6` records.
- Both measurements reuse the existing count/TopK functions without changes:10,000fixedimages,layer4,all490,000spatialrows,SAEseeds1001/1002,countdefaults and all3conditions,TopKk8/16/32in standardize/rescale for50epochs. The adapter has no row-sampling option.
- Dry-run default. Execution needs `--execute`, a reviewed manifest with exact source and registration commits/marker, complete LF-normalized source/config/subset pins, clean checkout, exact runtime, unchanged numerical defaults and explicit work storage. TF32is disabled. Child caches and temporary locations route to the explicit work directory; local Cstorage is refused.
- Resume compares source/registration/manifest/runtime/checkpoint/seed/config/stage/subset metadata and the exact fresh-zero record identity. Partial orphaned bundles fail before image/model work. Hub writes use a fresh parent-commit precondition and refuse existing paths; conflicts stop rather than overwrite or automatically retry.

Fresh-zero **activation norms** set the rescaling target. Future analysis must separately normalize fitted readout scores by the fresh zero's fitted score; that analysis is deliberately not implemented here. Old four-point analyses/primaries remain untouched. No causal fraction, cross-series sign call or curvature classifier is added.

## Safe offline usage

From the repository root:

```sh
uv run python scripts/set_a/week9_full_epsilon_execution/measure.py --arch resnet18 --norm linf --epsilons 0.5
uv run pytest tests/test_week9_full_epsilon_execution.py
```

The first command prints an inventory-only dry-run plan and needs no token,GPU,checkpoint or image. Do not turn `execution_manifest_PROPOSAL.json` into an approval by filling fields casually: its source/registration/runtime fields intentionally remain unset and its status is non-executable. The final source commit can only be named after code review, commit and real-runtime preflight. The manifest's proposed adapter hash must be refreshed after any code change.

## Remaining execution gates / limitations

1. Mentor/owner registration and review of the separate secondary full-series design, including known seen-data chronology. No unreviewed manifest is accepted by the execute gate.
2. Review/commit this adapter and freeze its actual source identity, then obtain real GPU/checkpoint/subset-order validation. NCSA's A10080GBPCIe/Torch2.6.0+cu124 is only a candidate; the recent missing-module failure means runtime readiness is not established.
3. Pin exact GPU,Torch,torchvision and Python for all measurements. Actual host/GPUmemory and elapsed time need a bounded resource check. Raw deepest-stage activation storage is roughly0.935GiB(RN18) or3.738GiB(RN50), before copies and fitting state.
4. Review the model-card accuracy-check policy for newly added labels. This proposal retains the existing runner's1point checks for known Linf1,4,8; all other accuracies are reported. It does not silently invent new stopping thresholds or new reference choices.
5. Offline contracts have not exercised a real model load, preprocessing, extraction, fitting, upload, or real Hub conflict. There is no full-suite or real-runtime success claim. Frozen measurements can still have optimization/convergence limitations; a recipe guard does not establish scientific validity.

Teammate X3 code, branches and shared Overleaf are outside this task and remain untouched. The parent committed the reviewed local proposal after the offline checks; publication requires the owner's claim check. No full-epsilon production submission has been made.
