# Full-ε ImageNet model selection, January 1, 2027

Select all 26 checkpoints in [selection.json](selection.json). The three zero models are complete. Keep all 23 nonzero radii. There are no compute exclusions or exceptions to the series order. The four-point analyses remain primary.

## Decision and chronology

- [#125](https://github.com/msyvr/superposition-and-adversarial-robustness/pull/125) merged at `b280d1912d1b8e5de4a53b50b0aabfdd847d6368`. The measurement source is `3836cd02054e6c783c8a4d6cf63bdc97c7ef4764`.
- The three zero jobs used the committed [#128](https://github.com/msyvr/superposition-and-adversarial-robustness/pull/128) manifest at `a8840a911720216b55a7ec9fdd9f10b0df3efd51`. They ran **before review and merge of #128**, earlier than its readiness note specified. The [timing update](https://github.com/msyvr/superposition-and-adversarial-robustness/pull/128#issuecomment-8272785206) predates the first measurement. The timing and use of the three references remain under review.
- Array 13595867 was submitted January 1 at 04:08 UTC (December 31 in Illinois). Measurement began at 07:25 UTC and finished at 10:52 UTC. This selection follows the three timings and the zero diagnostic. No nonzero full-series fits had run at selection time.
- **January 1 scheduling update before nonzero execution.** The earlier plan was to wait for both PRs to merge before running any nonzero model. To allow for queue delays ahead of January 8, the 23 jobs were submitted on hold as Slurm array 13607384. We released the array at 21:25:14 UTC after publishing the dated selection and while external review was pending. This departs from the timing stated in #128 and its manifest. The December 31 registration requires a committed selection before the first nonzero run. Commit `5ce0e7d` contains that selection. The manifest, selection, measurement code, settings and model list are unchanged. The launch checks use the two published commits in place of the local requirement that both already be on main. Results remain provisional until review. If a change is needed, reconcile affected records before use.

## Feasibility

All tasks ran on an NVIDIA A100 80GB PCIe with Python 3.12.7, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124 and TF32 disabled. Both ℓ₂ accuracies passed the one-point check. No published ℓ∞ zero accuracy is available.

| Array task | Series | Clean top-1 | Measured seconds | Peak allocated / reserved (GiB) | Nonzero models | Projected GPU-hours |
|---|---|---:|---:|---:|---:|---:|
| 0 | ResNet-18 ℓ∞ | 70.05% | 789.09 | 1.39 / 1.84 | 5 | 1.10 |
| 1 | ResNet-50 ℓ₂ | 76.21% | 10,742.25 | 6.17 / 7.47 | 9 | 26.86 |
| 2 | ResNet-18 ℓ₂ | 70.24% | 819.17 | 1.39 / 1.84 | 9 | 2.05 |

The projection multiplies each measured zero runtime by the remaining model count for that series. Unrounded times give **30.00 GPU-hours** in total. This excludes queue delay, startup, failed jobs and possible refits. Nonzero models may take different amounts of time. The memory columns are PyTorch allocator peaks. All three zero jobs completed under the four-hour job limit.

## Baseline diagnostic

[Paired scores](zero_comparison.csv) cover three count conditions and two TopK conditions at each of k = 8, 16 and 32 for each series. Differences are fresh minus original. Each spread is the absolute difference between the two seeds. None serves as an exclusion threshold.

The ResNet-50 ℓ₂ raw count mean fell from 1296.92 to 1222.84 (−5.71%). The two seed changes were +9.72 and −157.88. The standardized k = 16 error changed by less than 0.00006 in absolute mean in every series. The old and fresh runs differ in runtime or hardware, so these contrasts cannot isolate a cause. Each new series uses its own fresh zero for rescaling and score normalization.

For replay use model repository `algoverse-iua/week2-c1-checkpoints`. The original snapshot is `3bacf8f89c3f5282737944ed2cc7744c32c580ba` under `set_a_c6/{resnet18_linf,resnet50,resnet18}/eps_0/layer4`. The fresh snapshot is `9f07618c36937e40b91ca6adab0a80e496480acc` at the exact paths listed in the selection. All 18 fresh JSON files matched the corresponding local files byte for byte. The selection records the frozen measurement code's digest of each parsed JSON value.

## January 2, 2027 (UTC) — timing and timeout handling

Slurm reports that the three zero jobs ran on `ccc0351` from 07:25:13 to 10:52:43 UTC on January 1. The selection was committed at 20:53:00 UTC. The first nonzero allocation began at 01:40:45 UTC on January 2, after publication and before external approval. The [timing note on #128](https://github.com/msyvr/superposition-and-adversarial-robustness/pull/128) records both missed approval requirements. Use of the references and dependent results remains provisional.

The four-hour wall limit applies separately to each task. The ResNet-50 zero took 2 h 59 min 23 s of Slurm time, leaving about one hour of margin. A timeout does not change the selection.

- Slurm does not automatically requeue a timed-out task. Other array tasks can continue. Record the task, checkpoint, exit status and elapsed time. Preserve the logs, scratch files and Hub revision. Exclude the incomplete bundle from analysis.
- Check all six expected paths against the job receipts, frozen recipe, checkpoint, registered runtime and fresh same-series zero. Reconcile any partial upload before considering a retry. Do not overwrite files, substitute another platform or use old measurements. Even six files require reconciliation if the job lacks a completion receipt.
- Document any recovery separately before retrying the same checkpoint. Report any missing fit. Do not silently shorten the grid or fit a slope on the survivors. If completion proves infeasible, record the compute reason and obtain a dated decision before analyzing a changed grid. The registration requires zero, the highest radius and at least four models for a linear slope, and at least four positive radii for a log slope.

## Scale of the ResNet-50 baseline change

The raw count changed by +0.79% for seed 1001 and −11.63% for seed 1002, each relative to its own old value. The original seed separation was 9.43% of the original mean. For comparison, in the [original four-point series](../week3_c6/set_a_c6_resnet50.csv) the mean raw count rose 12.68% from ε = 0 to ε = 1. The change for one seed is therefore comparable in magnitude to that first step. This comparison is descriptive. The two seeds are fits on one checkpoint, and the rerun does not isolate the effect of hardware or software.
