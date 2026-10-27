# Independent review: Week 2 C3, B5, P3/P4 and B4

27 October 2026. Review only; no shared source, Git state, Google document, trained model or published outcome was changed. The bounded work was source inspection, existing small unit tests and arithmetic replay of saved tables. No full SAE training or scientific sweep was run.

## Findings requiring action

### 1. C1/C2/C3 use final checkpoints while current preregistration says best epoch

This is a confirmed protocol mismatch, not an assumption about whether the two checkpoints differ in practice.

- `current_prereg.md`, Section 8, states that the kept model is the epoch with best CIFAR-10 test accuracy (under attack at positive training epsilon), **rather than the last epoch**.
- The C1 source notebook actually saves the live final model as `model.pt` (cell 0, line 248). It separately writes `best_state` into `best_model.pt` (lines 250–253).
- C2 actually downloads `model.pt` in its notebook cell 1, line 56, and puts that exact path into its metadata at line 81.
- All nine C3 result files explicitly identify those `model.pt` paths, one for each run and condition.

The excerpts are saved as `c1_checkpoint_code.txt` and `c2_checkpoint_code.txt`; the notebooks and README snapshots are retained under `c1/` and `c2/`.

**Before freezing or calling these the preregistered baseline:** Monica must decide whether to retain final checkpoints with an explicit documented change or use the already-saved best checkpoints and recompute the dependent activations/counts. This review does not silently select either option. It does not claim that changing checkpoints will change the result, only that the recorded choice and executed choice differ.

### 2. C3 tests fail normal collection because their import does not match the module location

The module is `src/iuha/measure/count.py`; `tests/test_count.py:8` says `import count as C`. The branch's pytest configuration adds `src` to the path, not `src/iuha/measure`.

- Running the unmodified test from the isolated branch snapshot fails with `ModuleNotFoundError: No module named 'count'`.
- Adding the actual module directory to the path for a **diagnostic rerun only**, with the same unmodified module and tests, gives **15 passed**. Nothing was repaired in the remote or shared checkout.

A package import such as `from iuha.measure import count as C` is needed at integration, or the team must deliberately choose and consistently implement another path. The preregistration currently spells the path `src/iuha/measures/count.py` (plural); the actual C3 module and P3 consumer use `iuha.measure.count` (singular). That documentation difference should be resolved consistently; the singular P3/C3 combination itself is internally compatible.

### 3. The C3 branch does not declare the runtime it imports

The snapshotted `pyproject.toml` has NumPy/SciPy/Matplotlib dependencies but no Torch dependency/group, while the new module and tests import Torch. The current standard repository runtime has no Torch import specification. The review used the existing D-drive Torch installation (2.13.0+cpu), plus the already-installed pure-Python pytest package from the repository environment. No package was downloaded or installed.

Before relying on a fresh repository `uv run pytest`, the owners need a documented, reproducible Torch runtime/dependency choice. This is an integration issue; it is not evidence against the saved scientific results.

## Source and formula checks that passed

### C3 count

Against the current preregistration's effective-count contract, the implementation has the intended:

- `[N,C,P]` image/channel/position layout and row order, per-row L2 mean norm, condition-specific per-channel population standardization;
- tied ReLU autoencoder, Xavier encoder initialization, zero encoder bias, no decoder bias, reconstruction MSE plus lambda times **mean** absolute latent activation;
- lambda .1, expansion 4 unless the caller supplies the toy's 200 atoms, Adam .001, batches 128, maximum 800 epochs, patience 50, and a deep-copied best state;
- 10,000 seeded fitting rows without replacement and count evaluated over all measurement image/position rows;
- count `exp(H(p))` from atom activation totals, with the documented 1e-10 smoothing;
- four-fit model average: clean seeds s1/s2, and at epsilon zero clean activations again with s3/s4; at positive epsilon adversarial activations with s1/s2;
- evaluation-mode safeguards in the activation-extraction helper.

The function-level tests pass after the import-path diagnostic. This verifies those tested calculations and interfaces. It does not establish that every external notebook obeys the interface, reproduce the original authors' full pipeline, or independently refit the saved C3 SAEs.

### B5 decision rule

**48 tests passed unchanged** in the isolated snapshot. The inspected equations match the current preregistered rule:

- Each activation condition is normalized by its own epsilon-zero model mean.
- R_P and R_G are OLS slopes across model runs; their intervals use runs minus two degrees of freedom.
- Delta is the slope of the per-model normalized difference, retaining the model pairing.
- The count's published sign is positive; TopK error's is negative.
- The code follows the registered not-reproduced / changes-under-control / remains / inconclusive classification.
- Weight-measure comparisons use Welch intervals on supplied per-restart values; the caller must first average within the registered common superposition range and enforce the inclusion exclusions.
- Toy count differences have no invented published sign or reproduction outcome.

No blocking formula or rule-transcription error was found in B5. The module consumes prepared model/restart summaries; tests do not establish independence of actual model runs or correctness of upstream range selection. Those are data/protocol responsibilities, not missing calculations that should be guessed inside the classifier.

## Saved small-result replay

The code `audit_saved_tables.py` recomputes the following from the committed per-fit/per-model summaries. `saved_table_audit.json` contains exact numbers and provenance checks. This is independent arithmetic replay of recorded values, **not** independent reproduction of training or SAE fitting.

### P3: failed, as already reported

- All 300 models and all 1,800 fit-to-condition means were checked; the means reproduce exactly.
- Raw count versus stored count: Spearman **0.5505087962024466**, below the fixed .9 threshold: **fail**.
- Global rescale: **0.5556239447313571**; standardized: **−0.5260822392118092**. These recorded secondary numbers also reproduce.
- The exact SHA256 of C3's snapshotted `count.py` is `92e7e69bda16e076607148562be555393457e9361d3c000a7cde428275f8f512`, identical to P3's recorded source hash.

The preregistration explicitly says this failure means the count is **not validated at this toy size**, and real-network count outcomes are read as reproduction only. It does not validate the count as true concept number, and the failure should not be omitted because its computation succeeded.

### P4: passed on the available overlap of grids

- Ten compared reference points; five reference points lie outside the team's grid and are not compared.
- Every relative-gap formula reproduces exactly.
- Largest absolute gap: **0.05097236965816154**, below the fixed .1 passing threshold.
- Saved outcome **pass** is arithmetically consistent. This does not claim replication outside the team's sparsity grid or independent recovery of the reference file's original training.

### B4: bounded tuning test succeeded; full inclusion not yet assessed

- Tested coefficient **3.1622776601683795e−5** gives mean FPD **3.8185248057047527**, against the restart-zero adversarial target **3.7642471313476564**.
- Relative gap **0.014419264321166914** (1.4419%) is inside the .02 tuning tolerance.
- Recomputed step means/gaps differ by at most 4.45e−16.
- The JSON and README explicitly state that the ten-restart inclusion rule is **not applied**, no vulnerability comparison is reported, and this coefficient is **not reused** for the later grid. That distinction is correct.

This is one sparsity's rule test against an outside-grid restart, not a completed matched-control arm or a robustness result.

### C3: saved count summaries are internally consistent

Each condition's model count equals the mean of its four recorded fit counts. All nine records use epsilon zero, seeds 1001–1004, the same 10,000-image fingerprint, and the final checkpoint paths described above. The reference norm is the arithmetic mean of the three model norms, **5.006533234712719**.

| Training run | Raw | Global rescale | Standardized |
|---|---:|---:|---:|
| 0 |54.15911273|54.03045651|199.40759426|
| 1 |54.86388883|55.17329222|199.77539897|
| 2 |53.81694686|53.56620839|190.62642869|

There are no positive-epsilon training models in these C3 summaries. They do not estimate an adversarial-training slope or justify any of B5's activation outcomes yet.

## Review evidence and stopping decision

- Remote revisions: `count/REVISION.txt`, `decision/REVISION.txt`, `toy/REVISION.txt`.
- Exact source snapshots: branch-specific subfolders. No shared files changed.
- Test evidence: `count_tests.log` (actual import failure), `count_tests_adjusted_import.log` (diagnostic 15-pass run), `decision_tests.log` (48-pass run). Commands are logged. Initial attempts also revealed pytest was absent from the Torch runtime; the bounded rerun appended the existing pure-Python pytest installation, without replacing the scientific packages.
- Arithmetic: `audit_saved_tables.py`, `saved_table_audit.json`.
- Checkpoint code evidence: `c1_checkpoint_code.txt`, `c2_checkpoint_code.txt`.

Stop here. Resolve the checkpoint choice with Monica and the module/runtime integration with the owners; preserve P3's failed gate and P4/B4's limited successful checks. No new fitting, adversarial grid or scale sweep is required to complete this review.
