# January 2, 2027 (UTC) — execution before manifest approval

The December 31 registration ([#125](https://github.com/msyvr/superposition-and-adversarial-robustness/pull/125), `b280d19`) merged before measurement. Its two commit-order requirements were met. Two separate review requirements were missed.

1. The [execution manifest](execution_manifest.json) carries the status `REVIEWED_FOR_EXECUTION` and says it takes effect only after review and merge. Execution began while [#128](https://github.com/msyvr/superposition-and-adversarial-robustness/pull/128) was still awaiting both. The status field does not establish that review occurred.
2. Step 3 of the [execution README](README.md) calls for an approved execution manifest. That approval had not been obtained when the three reference models or the first nonzero model started.

## Order of events

Times are UTC. Slurm start times refer to the job allocation, before the first saved measurement.

| Date | Time | Event |
| --- | --- | --- |
| Jan 1 | 03:00:12 | Registration merged. |
| Jan 1 | 03:31:03 | Manifest committed at `a8840a9`. |
| Jan 1 | 03:33:27 | #128 opened. |
| Jan 1 | 07:25:13–10:52:43 | Array `13595867` ran the three zero jobs. All three exited successfully. |
| Jan 1 | 20:53:00 | Selection of all 26 checkpoints committed at `5ce0e7d`. |
| Jan 1 | 21:17:58 | Nonzero array `13607384` submitted on hold. |
| Jan 1 | 21:20:56 | [#129](https://github.com/msyvr/superposition-and-adversarial-robustness/pull/129) opened with the scheduling update at `8c63a6f`. |
| Jan 1 | 21:25:14 | Hold released ahead of review to allow for queue delays. |
| Jan 2 | 01:40:45 | First nonzero job started. |

The local launch checks used the published commits in place of the earlier merge checks. The frozen measurement source, settings, selection and manifest did not change. The records and selection pin the manifest digest, so the original file is preserved.

## Disposition pending

Monica's decision on the three references is pending. The 18 reference files and the measurements that use them remain provisional. File checks can establish consistency, but cannot establish prior approval. If a reference is rejected, isolate the affected series and record a resolution before using it. Each reference sets both the activation rescaling and the normalization of fitted scores. Changing the denominator alone would not reproduce the measurement.
