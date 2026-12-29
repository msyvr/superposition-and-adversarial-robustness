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

### NCSA synthetic check

[Job 13549704](checks/13549704.json) passed on an NVIDIA A100 80GB PCIe with Python 3.12.7, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124 and TF32 disabled. Each arm used a tiny classifier and one batch of 128 fabricated examples per epoch. Restoring the in-memory checkpoint after epoch one reproduced the second epoch's outputs and model state exactly in all three arms.

| Training arm | Epoch 1 perturbation RMS | Epoch 2 perturbation RMS |
| --- | ---: | ---: |
| Gaussian | 0.083765 | 0.080980 |
| Bounded random start | 0.005757 | 0.005663 |
| Clean with weight decay | 0 | 0 |

The monitor preserved the CPU and GPU random states and the BatchNorm batch counter. This check covers the training steps and in-memory replay only. It used no CIFAR-10 data and cannot establish a scientific effect or verify a full ResNet restart.

Run `python scripts/set_b/week11_control/verify_smoke.py` from this revision to verify the saved values and six source hashes offline. Four files match this draft. The [submitted runtime](checks/runtime_13549704.py.txt) checked only the A100. The later training GPU requirement has not been tested by this fixture. The [submitted arm.py](checks/arm_13549704.py.txt) predates the revised pilot grid. Its training functions and Run class match the draft. In arm.py the two changed functions, decide and planned_runs, have separate CPU tests. This GPU job did not exercise pilot selection.

## Interpreting the controls

The pinned CIFAR-10 recipe uses ten PGD steps. In upstream training.py, adversarial_train_step calls model.train(), evaluates the clean inputs, generates adversarial examples and evaluates them again. In attacks.py, attack_pgd calls the model in each iteration without switching to evaluation mode. Each BatchNorm layer on this path therefore updates 12 times per batch, compared with two for Gaussian and bounded noise and one for clean training. The inner loop calls model.zero_grad() before each backward pass. No reset separates its last backward pass from the final combined-loss backward pass, so the optimizer also receives the last attack gradient. The comparison changes more than perturbation direction. Recalibrating running statistics cannot undo differences in training.

Pilot decisions and primary outcomes always use stored statistics. The paired screens also report clean accuracy, mean activation norm and the norm ratio using the three NCSA baselines recalibrated in the same way. Flag changes over 0.5 percentage points or a change in whether the norm ratio reaches 1.18. Only a change over 5% in the mean comparison statistic triggers additional count fits. Report these beside the stored reading. Pilot diagnostics stay separate from the selection inputs.

The replay checks the saved audit against the individual screens. The final Gaussian endpoints cover the target range when their three-seed mean clean accuracies are at least 84.0% at the low level and at most 78.7% at the high one. A high endpoint below 77.7% is flagged and retained. The narrower comparable-cost claim requires endpoints within 0.5 points of 84.5% and 78.2%, no fallback grid. A level reaches the norm threshold if the ratio of its three-seed mean to the three-seed NCSA mean reaches 1.18. Report all contrasts with their pass status, even for failed levels.

## Execution after review only

1. Keep the code and dated section in separate reviews. Both must be merged. Fetch origin/main. In a later commit on main place execution.json in this directory. Include status REVIEWED_FOR_EXECUTION, registration (the merge SHA carrying prereg-set-b-nonadversarial-v1), prereg_sha256 (the entire docs/prereg.md Git blob at that merge, SHA-256 of its content), source (full immutable code SHA), runtime (measurement, EXPECTED from runtime.py), training_runtime (TRAINING from runtime.py), and baseline_sha256 (lists in seed order returned by stage.pins()). Record the approved code and registration separately. No executable manifest ships with this proposal.
2. Use an isolated clean checkout of source, on Quadro RTX 6000 for training and NVIDIA A100 80GB PCIe for measurement. Both stages use Python 3.12.7, torch 2.6.0+cu124 and torchvision 0.21.0+cu124. The training environment includes upstream dependencies. Set both TF32 flags off, use local scratch caches and keep Python bytecode out of the checkout. Use one process per run and the reviewed platform for each stage. Stage all ten CIFAR-10 classes in DATA/cifar-10-batches-py. Stage the six weights from references.json in CACHE under their SHA-256 filenames. The original pins come from week4_a7/final_verification.json and week10_c5_layer3_refit/checkpoint110.json.
3. PLAN denotes the full execution document commit. WORK is unique to this study. The first wave has 12 jobs. Inspect the deterministic list before assigning indices. The bounded models are separate from the nine pilots. The kit refuses uploads, preserves 10-epoch checkpointing and reports final model and history hashes. Archive failed attempts and obtain a dated decision on incomplete runs.

```sh
python "$K/stage.py" --cache "$CACHE" --work "$WORK"
python "$K/execute.py" --work "$WORK" --data "$DATA" --plan "$PLAN"
```

For a reviewed index append `--execute INDEX` to the second command. For pilot screening use `measure.py` with the same work, data and plan and a standalone `--execute`. This phase uses no count or TopK routines for fitting. Review the entire pilot table and diagnostics, then commit the candidate JSON unchanged as selection.json in this directory. The selection record retains all nine pilot rows. In ascending Gaussian order, exclude a finite sub-50% pilot only above a high endpoint already established by a smaller valid pilot. Record these levels in `excluded_above_high`. An otherwise valid sub-50% pilot at 1.0 also permits the fallback if no high endpoint is usable and all fallback levels are available. A sub-50% decay pilot is immaterial when a selected Gaussian pilot already reaches 1.18. Record these in excluded_on_fallback and excluded_decay. Missing pilots, nonfinite results, invalid norms and all other pilot failures require a dated amendment before reading counts.

Only selected Gaussian pilots can suppress the decay sweep by reaching 1.18. The list `selected_pilots_at_norm_threshold` identifies them. An interpolated level has no pilot. Do not estimate its ratio or revisit the sweep decision after training. When this list is empty, apply the decay-side rule below. The final models must independently demonstrate any claimed match.

4. Add `--selection COMMIT` to inspect the second wave and to launch each authorized index. This adds 6 or 10 runs plus one if interpolation is required. Reuse each selected pilot. The cap is 23 training runs. The low endpoint must be below the high one. Minimize the absolute distance to the geometric mean on the original scale (0.06 and 0.50 give 0.12). For adjacent levels use the geometric mean rounded to two decimals with all three seeds (0.25 and 0.50 give 0.35). If both decay sides reach 1.18, prefer the pilot closest to 1.25, then higher accuracy. Unresolved cases require a dated amendment before any count is read. Use the same selection for the final measure.py invocation only after all required models finish. Keep the work tree and the original pilot report together. One measurement process writes to each report directory. Files are exclusive. Both references have their own paths. Comparisons after BatchNorm recalibration use a fresh model copy. The original clean-image measurement code is unchanged.
5. Replay with `python "$K/report.py" --selection PATH_TO_SELECTION_JSON --folder "$WORK/reports/$PLAN/$COMMIT" --out "$WORK/analysis.json"`. Retain all raw records, including failures, every 50-epoch TopK history, noise accuracies and BatchNorm checks. Final readings use the rescaled count with the NCSA baseline. Report the separate T4 sensitivity, unadjusted Welch intervals and the direction alone using seeds 43 and 44. At each Gaussian level, including 0.06, require all three noise accuracies to reach 71.2% at the 0.20 test setting. Withhold the Gaussian slope and sign comparison if any level fails. All level contrasts remain visible. A rise at any level, including one that failed, or a positive supported trend rules out a bound. Otherwise include all passing levels by name if at least one has stored mean clean accuracy ≤84.5% and all their upper factors are strictly below the clean-input minimum (NCSA 2.961, T4 2.885, compared before rounding). One qualifying level suffices. An upper factor is one plus the upper endpoint of the normalized difference interval. No bound applies to failed levels. The separate bounded-noise arm retains its own rule. Never interpret a missed robustness benchmark as a flat count response. Report count and TopK as measurements only.

Use the same clean-accuracy axis for the comparison figure. Plot one point per trained model, distinguish the three control types, and identify pilot models. No figure or effect estimate exists before measurements.
