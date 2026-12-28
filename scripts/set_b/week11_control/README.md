# Set (b) training controls

Proposed implementation for review. The software check uses twelve fabricated inputs per example and a tiny network. It never loads CIFAR, estimates an effect or saves model weights. No study fit is authorized by this branch. The existing C5 path remains the default. The adapter activates only when a control identity is supplied.

## Before registration

Use the project environment for offline checks from the repository root.

```sh
K=scripts/set_b/week11_control
python -m pytest -q tests/test_nonadversarial_control.py
python "$K/report.py"
```

The second command replays historical clean-only rescaled slopes, using only the named three-run baseline and nine adversarial models per reference. It uses the clean component for each archived model. The T4 CSV also contains three NCSA baselines, which must be excluded. In new measurements all four fits use clean inputs. The minimum factor in the archived clean contrast differs from the minimum of the archived four-fit mixed-input counts. The threshold comes from the actual comparator. A minimum among observed models is descriptive.

For the two-epoch software check use the pinned GPU environment, set CONTROL_AUTHOR_DIR to the upstream experiments/adversarial folder at acd8e776a7a484488726378724f4b1b047837947, and run `python -B "$K/smoke.py"` from a fresh scratch directory with K resolved to an absolute path. The source hashes in upstream.json are checked before importing the original controls. The monitor uses the original ten-step PGD. The fixture checks two noise forwards versus one clean forward per optimizer step, logs perturbation RMS, and repeats epoch two from an in-memory checkpoint including optimizer and RNG. A failure stops the check. Treat a pass as a software test only. Full model throughput, study convergence and restart on a real saved network remain unmeasured.

## Execution after review only

1. Keep the code and dated section in separate reviews. Both must be merged. Fetch origin/main. In a later commit on main place execution.json in this directory. Include status REVIEWED_FOR_EXECUTION, registration (the merge SHA carrying prereg-set-b-nonadversarial-v1), prereg_sha256 (the entire docs/prereg.md Git blob at that merge, SHA-256 of its content), source (full immutable code SHA), runtime (exactly EXPECTED from runtime.py), and baseline_sha256 (lists in seed order returned by stage.pins()). Record the approved code and registration separately. No executable manifest ships with this proposal.
2. Use an isolated clean checkout of source, on NVIDIA A100 80GB PCIe with Python 3.12.7, torch 2.6.0+cu124 and torchvision 0.21.0+cu124. The training environment includes upstream dependencies. Set both TF32 flags off, use local scratch caches and keep Python bytecode out of the checkout. Use one process per run and one reviewed platform. Stage all ten CIFAR-10 classes in DATA/cifar-10-batches-py. Stage the six weights from references.json in CACHE under their SHA-256 filenames. The original pins come from week4_a7/final_verification.json and week10_c5_layer3_refit/checkpoint110.json.
3. PLAN denotes the full execution document commit. WORK is unique to this study. The first wave has 12 jobs. Inspect the deterministic list before assigning indices. The bounded models are separate from the nine pilots. The kit refuses uploads, preserves 10-epoch checkpointing and reports final model and history hashes. Archive failed attempts and obtain a dated decision on incomplete runs.

```sh
python "$K/stage.py" --cache "$CACHE" --work "$WORK"
python "$K/execute.py" --work "$WORK" --data "$DATA" --plan "$PLAN"
```

For a reviewed index append `--execute INDEX` to the second command. For pilot screening use `measure.py` with the same work, data and plan and a standalone `--execute`. This phase uses no count or TopK routines for fitting. Review the entire pilot table and diagnostics, then commit the candidate JSON unchanged as selection.json in this directory. Record any exception separately and stop if the criteria are ambiguous.

4. Add `--selection COMMIT` to inspect the second wave and to launch each authorized index. This adds 6 or 10 runs plus one if interpolation is required. Reuse each selected pilot. The cap is 23 training runs. The low endpoint must be below the high one. Minimize the absolute distance to the geometric mean on the original scale (0.06 and 0.50 give 0.12). For adjacent levels use the geometric mean rounded to two decimals with all three seeds (0.25 and 0.50 give 0.35). If both decay sides reach 1.18, prefer the pilot closest to 1.25, then higher accuracy. Unresolved cases require a dated amendment before any count is read. Use the same selection for the final measure.py invocation only after all required models finish. Keep the work tree and the original pilot report together. One measurement process writes to each report directory. Files are exclusive. Both references have their own paths. Comparisons after BatchNorm recalibration use a fresh model copy. The original clean-image measurement code is unchanged.
5. Replay with `python "$K/report.py" --selection PATH_TO_SELECTION_JSON --folder "$WORK/reports/$PLAN/$COMMIT" --out "$WORK/analysis.json"`. Retain all raw records, including failures, every 50-epoch TopK history, noise accuracies and BatchNorm checks. Final readings use the rescaled count with the NCSA baseline. Report the separate T4 sensitivity, unadjusted Welch intervals and the direction alone using seeds 43 and 44. Never interpret a failed manipulation as a flat response. Report count and TopK as measurements only.

Use the same clean-accuracy axis for the comparison figure. Plot one point per trained model, distinguish the three control types, and identify pilot models. No figure or effect estimate exists before measurements.
