# Week 4 A7: matched NCSA epsilon-zero controls

Prepared for review; **no control training has started**. This implements Monica's November 3 A7 addition. The original epsilon-zero models used T4 GPUs and the week-2 notebook, while the adversarial models use NCSA and the launch kit. These three controls measure sensitivity to that combined GPU/code-path difference; they do not isolate its two causes.

## Locked question and smallest useful test

Train exactly three ResNet-18 CIFAR-10 controls at epsilon=0, seeds 42, 43, 44, using the same pinned kit commit as the nine adversarial models: `485a9362e61b3ffc24b9f212a00f44df6d6eee6c`, authors commit `acd8e776a7a484488726378724f4b1b047837947`. Keep 200 epochs, batch 128, all ten classes, TF32 off, per_epoch_adv_eval=false, the 1,000-image monitor and ten-epoch checkpointing. Stop after those three verified final models; do not select seeds, alter the recipe or add controls based on their results.

`ncsa_epsilon0.toml` is the pinned a100.toml with exactly two parsed values changed: runs.epsilons=[0.0] and storage.prefix=`set_b_ncsa_controls/cifar10_resnet18/batch128`. The unmodified kit's code hashes and this comparison are recorded in preparation.json. The original T4 files and nine adversarial runs are preserved.

## Execution after review

Keep the original training checkout pinned; do not pull it. Supply this config externally to the unchanged kit. The execution wrapper may set work_dir in a runtime copy to `/scratch/idas3/iuha_set_b_20261101/a7_controls/work`, and route all caches, logs and output to scratch. This is a storage adaptation, not a scientific setting. The checked-in work_dir retains the base config's value so its only parsed differences are epsilon and prefix; **do not use the home-directory default on NCSA**.

The separate HF prefix avoids the kit mistaking the existing T4 models for completed controls. Expected final paths in `algoverse-iua/week2-c1-checkpoints`:

- `set_b_ncsa_controls/cifar10_resnet18/batch128/eps_0.0/run_0/model.pt` (seed 42)
- `set_b_ncsa_controls/cifar10_resnet18/batch128/eps_0.0/run_1/model.pt` (seed 43)
- `set_b_ncsa_controls/cifar10_resnet18/batch128/eps_0.0/run_2/model.pt` (seed 44)

Submit one assigned model per GPU using the existing run locks/checkpoint-resume infrastructure, checking scheduler, scratch and HF before submission. Start when slots free up, giving the nine existing adversarial runs priority. Measure epsilon-zero runtime rather than assuming adversarial timing: training has no attack step but the per-epoch monitor still does. Choose wall time from measured total runtime including uploads. Scavenger resumes/mixed GPUs remain permitted; secondary is suitable only if measured remaining duration safely fits its four-hour limit. Never duplicate an active, queued or completed control.

Use run_info.json, uploaded logs and the A0 segment/resume audit; each start's log marker establishes its segment even if identical HF metadata is deduplicated. Verify actual 200-epoch completion, model/checkpoint consistency, hashes, configuration and complete logs before delivering final paths. File existence alone is insufficient.

## C1 and C4 handoff

C1 measures these controls at layer4.1 with exactly the same procedure as set (b): activation statistics; count in raw, standardized and globally rescaled conditions on clean and own-epsilon adversarial inputs with two SAE seeds; TopK errors at k=8,16,32 on standardized/globally rescaled clean activations with two seeds; comparison statistic in the count's three conditions. Epsilon-zero attacks have zero radius. Report the T4/NCSA baselines side by side, seed by seed. Use the existing measurement scripts when ready; this PR does not supply or run those fits.

C4 reports the primary a second time with these three controls supplying the epsilon-zero baseline and the corresponding normalization/global-rescale reference, beside the registered primary that uses the T4 models. Keep the nonzero-epsilon models, decision rules and other settings fixed. The registered primary does not wait for A7. B2 independently checks both outcomes before they are posted. No new numerical threshold is added for this sensitivity analysis.

## Verified checkpoint handoff

All three controls reached epoch 200. The final model tensors match the corresponding epoch-200 checkpoint, the histories and training logs cover the full run, and the local artifact hashes match Hugging Face. The independent checks and pinned Hub revision are in [final_verification.json](final_verification.json).

All paths are in the team's model repository, `algoverse-iua/week2-c1-checkpoints`, under `set_b_ncsa_controls/cifar10_resnet18/batch128/eps_0.0/`.

| Seed | Slurm job | Final path under that prefix |
| --- | --- | --- |
| 42 | 12189749 | `run_0/model.pt` |
| 43 | 12189750 | `run_1/model.pt` |
| 44 | 12189751 | `run_2/model.pt` |

The dated protocol was committed November 3 in `67f8d5b`, before the adversarially trained set (b) models were measured. PR #32 merged November 6 in `a46d19e`, after the three-run T4-baseline calculation appeared on the C4 branch. The A7 alternate-baseline comparison uses the same C1 Colab measurement setup at layer4.1.
