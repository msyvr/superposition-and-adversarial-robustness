# Week 3 A1: constructed-case autoencoder preparation

## What is completed

The input exporter and result collector are ready. Existing Week-2 A1 weights are reused, not reoptimized or redesigned. Local preparation produced **eight inputs** (pentagon and trained toy, each at base/scale/reduced-overlap/drop) and **80 pending jobs** (two measures x five SAE seeds x eight cases). No SAE was trained and no measured count or TopK result was invented. `preparation.json` is the small plan/provenance record, not an experimental outcome table. Large activation arrays remain ignored under `results/`.

This task completes the autoencoder columns of the existing constructed-case table: which measurements react to uniform scale, changed overlap and dropped concepts. The exact weight-based entries already exist in Week-2 A1. It is a diagnostic for what each measurement reads, not proof of a general causal effect of monosemanticity.

## Inputs and conventions

The exporter consumes the existing A1 `results.json` produced by the pinned A1 source (source commit/path in `[exact.week3_a1]`). It checks shapes, case names and agreement of each saved code's energy with the actual weights. It records the source-file hash and each code's canonical float64 weight hash. Reproduction can use the local original A1 output, or regenerate it with that task's source and original verified toy checkpoint. This preparation does not duplicate the source algorithm.

- Pentagon: five concepts in two dimensions, independent binary presence probability 0.2.
- Toy: 100 concepts in 20 dimensions, independent presence probability 0.1 and Uniform[0,1] active amplitudes.
- Each code receives 10,000 generated rows in `[rows, channels, positions=1]` layout. The same underlying source inputs are reused across its four changes. Input seed 2026102803 is an explicit new implementation convention for review.
- Count dictionary: twice the number of concepts, hence 10 atoms for the pentagon and 200 for the toy.
- TopK: expansion eight times hidden width, k=1 for these constructed cases only, proposed in the November 2 dated preregistration addition. This gives 16 latents for the pentagon and 160 for the toy.
- Five SAE seeds: 1001–1005. The first four were already selected for the shared count measure; 1005 is the proposed fifth seed for the five-seed A1 task, documented in the same dated addition and subject to review before fitting.

**Resolved for proposal, not yet registered:** the earlier k=16 plan retained all pentagon latents. The new plan uses k=1 in both bases, as proposed in `docs/prereg.md`'s November 2 dated addition. It imposes truncation but does not match the real-network active fraction exactly or guarantee any ordering. The change must be reviewed and merged before fitting. The shared TopK auxiliary loss and stopping rule remain subject to PR #22; no alternative implementation is supplied here.

## Run the preparation

```sh
uv run --locked python scripts/exact/week3_a1/prepare.py prepare \
  --a1-results PATH_TO_EXISTING_WEEK2_A1_RESULTS.json \
  --out results/week3_a1_inputs
```

Inputs are saved as eight NPZ files and a `jobs.json`; the directory must be new. The original local preparation used the previously checked `project1_toy/week2_track_a_20261026/constructed/results.json` outside the team checkout. That machine-specific path is not required by the program.

## What still depends on the shared modules

The actual five-seed measurement sweep must use the shared `count.py` and Mahesh's `topk.py`, with their agreed settings; this is not a replacement implementation of either autoencoder. The TopK module is in PR #22 and is not yet merged; its auxiliary-loss and stopping-check review must be resolved first. When both APIs are merged and the conventions above are reviewed, connect them to the job list. The exporter is not described as a completed SAE execution runner.

After measurements, provide a JSON list with one row per job:

```json
[{"case":"pentagon_base", "measure":"effective_count", "sae_seed":1001, "value":0.0}]
```

The number above is a schema placeholder, **not an observed value**. The collector rejects incomplete/duplicate jobs and nonfinite or negative measurements, so the illustrative single row cannot stand in for the full 80-row result.

```sh
uv run --locked python scripts/exact/week3_a1/prepare.py collect \
  --plan results/week3_a1_inputs/jobs.json \
  --measurements results/ACTUAL_MEASUREMENTS.json \
  --out results/week3_a1_collected.json
```

It reports every measured seed, mean and sample SD; SAE seed spread on a fixed code is not a confidence interval across independent trained networks. The Figure-1 renderer and comparison-table builder are also prepared. Once actual measurements are collected:

```sh
uv run --locked python scripts/exact/week3_a1/figure.py \
  --a1-results PATH_TO_EXISTING_WEEK2_A1_RESULTS.json \
  --measured-summary results/week3_a1_collected.json \
  --out results/week3_a1_figure1.png \
  --table results/week3_a1_figure1.csv
```

The five panels show FPD, squared-dot interference, fixed-energy interference, effective count and normalized TopK error. Rows are the three changes for each base code. The x-axis is changed minus base; measured SAE dots are paired by seed, with a separate mean mark, not an independent-network confidence interval. The CSV includes each prediction and the actual values without converting a small numerical deviation into a claimed scientific effect. Collector seed IDs are explicitly retained and sorted. Figure-table arithmetic is covered by synthetic unit fixtures. The renderer has no real SAE measurements yet, so no actual Figure 1 has been generated and no fake plotted values are supplied.

## Stopping decision and relation to the freeze

Preparation is finished; stop before parameter changes, SAE fitting or new research experiments. The original preregistration is frozen at `a0564d7`; the November 2 constructed-case addition is proposed and is not registered until reviewed and merged. P5 and the registered toy/adversarial comparisons are not run by this preparation. After the shared modules arrive, the next bounded task is the specified 80-fit A1 sweep and figure, not a search for a favorable code or penalty.
