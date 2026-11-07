# Week 4 A0: execution segments and natural resume checks

This implements Monica's November 3 additions to Week 4 A0. It records training execution; it does not alter training, calculate the primary, or impose deterministic operations. Scavenger preemption and mixed GPU models remain permitted under the mentor's execution policy.

## Final snapshot

All nine assigned adversarial models finished 200 epochs. `final_verification.json` records completed scheduler attempts, matching epoch-200 checkpoint and final-model tensors, complete histories and logs, and matched HF artifact hashes. The HF revision is `0e9dd20059f7a4d15476eabd4e114f2e22b17cbe`.

The uploaded logs contain 20 process starts and 11 resumes. Seven resumes permit comparison of the first completed repeated epoch. Every segment records the approved launch commit `485a9362e61b3ffc24b9f212a00f44df6d6eee6c` with TF32 off. The segment table retains the GPU changes.

Two repeated-epoch train-loss differences exceed the descriptive same-epoch range across the three seeds: 0.02:2 (seed 44) and 0.03:1 (seed 43). The former changes from an L40S to a Quadro RTX 6000. GPU-dependent PGD random starts can contribute to its discrepancy. The latter stays on the same GPU model and warrants the closer look described in the preemption note. The audit reports rounded log values without imposing a new acceptance threshold.

| Run (epsilon:index) | Epoch | GPU before | GPU after | Absolute train-loss difference | Same-epoch seed range |
| --- | ---: | --- | --- | ---: | ---: |
| 0.03:0 | 161 | Quadro RTX 6000 | Quadro RTX 6000 | 0.0000 | 0.0004 |
| 0.03:1 | 61 | Quadro RTX 6000 | Quadro RTX 6000 | 0.0050 | 0.0042 |
| 0.03:2 | 31 | Quadro RTX 6000 | Quadro RTX 6000 | 0.0010 | 0.0056 |
| 0.02:0 | 31 | Quadro RTX 6000 | Quadro RTX 6000 | 0.0020 | 0.0102 |
| 0.02:1 | 31 | Quadro RTX 6000 | Quadro RTX 6000 | 0.0043 | 0.0102 |
| 0.02:2 | 61 | NVIDIA L40S | Quadro RTX 6000 | 0.0030 | 0.0005 |
| 0.01:1 | 21 | Quadro RTX 6000 | Quadro RTX 6000 | 0.0017 | 0.0388 |

Source text hashes normalize CRLF to LF for portable replay. Binary checkpoint hashes remain byte-exact.

## Outputs

- `results/segments.csv`: one row per observed process start, with stable Slurm job ID, segment index, checkpoint/first/last logged epochs, GPU, Torch, commit and TF32.
- `results/resume_audit.json`: corresponding metadata, input hashes, and the first completed repeated epoch when available, compared field by field.
- `inputs/training_logs.json`: pinned uploaded per-run logs covering all 200 epochs. The independent verification checked both local and uploaded logs.
- `inputs/run_info_history.json`: run-info revisions retrieved from Hugging Face history. The collector scans back beyond the first production start.
- `inputs/jobs.json`: the authoritative assignment mapping retrieved from scratch, including requeued jobs under their original IDs.

Repeated identical metadata uploads can be deduplicated: eleven run-info revisions were found while logs show twenty starts. Consequently, the log's `run:` markers establish segment boundaries; matching HF revisions corroborate the values. A single HF revision must not be treated as proof that a run never restarted. Starts interrupted before their metadata log marker will require scheduler evidence and must not be invented by this parser.

## Reproduce

From the repository root:

```sh
uv run python scripts/set_b/week4_a0/audit.py \
  --logs scripts/set_b/week4_a0/inputs/training_logs.json \
  --metadata-history scripts/set_b/week4_a0/inputs/run_info_history.json \
  --jobs scripts/set_b/week4_a0/inputs/jobs.json \
  --out scripts/set_b/week4_a0/results
```

The CLI requires only Python's standard library. No model weights, data or tokens are needed to replay these committed inputs. A private-HF collector is included separately; it reads the token privately and never prints or saves its contents. Current live log snapshots were retrieved using the user's established SSH wrapper; the portable collector can also read logs locally on the cluster.

## Interpretation

Epoch metrics are rounded log values. Matching printed losses and accuracies is not bitwise parameter equality, and elapsed time is compared separately. For each resumed segment, compare the first completed epoch with the same epoch from before the interruption. The report retains both copies and differences, and shows the range across seeds at that epsilon when available. It does not impose a new numerical threshold for Monica's judgment of differences comparable to seed variation.

If a segment records TF32 on or a different commit, flag it and check the kit files before continuing from the last compliant checkpoint. If resume differences approach ordinary between-seed variation, present the excerpts for review under A0. Missing comparisons or incomplete metadata remain explicit. This audit does not silently discard segments, modify checkpoints, restart training, or declare an interrupted model scientifically invalid.

### Refreshing private inputs

Run on the cluster with its existing token file and log directory, or omit `--live-log-dir` to read only uploaded logs at a pinned HF revision:

```sh
python scripts/set_b/week4_a0/collect.py \
  --token-file /scratch/idas3/iuha_set_b_20261101/hf_token \
  --live-log-dir /scratch/idas3/iuha_set_b_20261101/logs \
  --jobs-json /scratch/idas3/iuha_set_b_20261101/production_jobs.json \
  --out /scratch/idas3/iuha_set_b_20261101/execution_audit_inputs
```

The output marks uploaded-log snapshots as potentially lagging. No credential is written to the collected output. Refresh the audit with these inputs and retain dated snapshots rather than erasing earlier evidence.

### Validation

Ruff passes and the combined branch passes 112 tests, including segment-boundary, naturally repeated-epoch, missing-evidence and differing-metric fixtures. These tests exercise the audit parser; they do not establish bitwise training reproducibility.
