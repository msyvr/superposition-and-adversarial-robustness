# Week 4 A0: execution segments and natural resume checks

This implements Monica's November 3 additions to Week 4 A0. It records training execution; it does not alter training, calculate the primary, or impose deterministic operations. Scavenger preemption and mixed GPU models remain permitted under the mentor's execution policy.

## Current snapshot

The November 3 snapshot contains nine assigned runs and ten observed process starts. All ten segments record the approved launch commit `485a9362e61b3ffc24b9f212a00f44df6d6eee6c`, Torch `2.6.0+cu124` and TF32 off. All observed GPUs are Quadro RTX 6000.

One segment resumes from epoch 30. Its previous segment ended at epoch 30, so the resumed segment's first completed epoch (31) is not present in the preceding segment. **There is no completed natural repeated-epoch comparison yet.** This absence is recorded, not counted as a passing check. Further restarts can provide the comparison without a duplicate training experiment.

This is an interim snapshot, not proof that any model has finished 200 epochs. Inputs and output hashes allow the audit to be rerun after later segments arrive. Source text hashes normalize CRLF to LF, so Windows and Unix checkouts verify identically; binary checkpoint hashes elsewhere remain byte-exact. This provenance-only revision does not refresh the historical snapshot or change segment/resume decisions.

## Outputs

- `results/segments.csv`: one row per observed process start, with stable Slurm job ID, segment index, checkpoint/first/last logged epochs, GPU, Torch, commit and TF32.
- `results/resume_audit.json`: corresponding metadata, input hashes, and the first completed repeated epoch when available, compared field by field.
- `inputs/training_logs.json`: live appended per-run logs retrieved from scratch through the existing authenticated SSH connection.
- `inputs/run_info_history.json`: run-info revisions retrieved from Hugging Face history. The collector scans back beyond the first production start.
- `inputs/jobs.json`: the authoritative assignment mapping retrieved from scratch, including requeued jobs under their original IDs.

Repeated identical metadata uploads can be deduplicated: nine run-info revisions were found while logs show ten starts. Consequently, the log's `run:` markers establish segment boundaries; matching HF revisions corroborate the values. A single HF revision must not be treated as proof that a run never restarted. Starts interrupted before their metadata log marker will require scheduler evidence and must not be invented by this parser.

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
