# Week 5: ImageNet ResNet-18 preliminary classification

The four released MadryLab L2 checkpoints (epsilon 0, 1, 3, 5) were measured using Ashlesha's unmodified set (a) script at c71cbcd, with --arch resnet18 and the fixed 10,000-image subset. Count uses the original settings; TopK uses 490,000 rows, seeds 1001/1002 and all 50 epochs, stop_early=False. Every saved record has TF32 off. All 24 records byte-matched the Hub at the pinned revision in `hub_verification.json`.

The original NCSA job 12338763 was preempted and resumed under its original ID. Completed result files were reused; the final 3m38s attempt alone is not the series' total runtime. `scheduler_history.txt` preserves both scheduler attempts. `execution_manifest.json` describes the last process start, not every file's GPU. Individual records carry their own GPU metadata, including H100 and L40S. The source hashes and pinned model revision are retained.

Before interpreting an outcome, the existing k=16 epoch 41–50 late-decline comparison gives:

| Condition | Epsilon range / mean seed spread | Set (b) reference | Reaches reference |
| --- | --- | --- | --- |
| standardize |8.604|17.0|no|
| rescale |9.946|5.9|yes|

Absolute declines are about 0.76–0.88 percent; the large ratio partly reflects a very small seed spread. The table displays rounded set (b) references; the verifier now uses the exact committed ratios 16.955066 and 5.877652. The flag was raised for review. Monica decided on November 15 that no refit is needed because the endpoint declines are almost equal; epsilon1 and the very small seed spread drive the range ratio. The TopK values had been seen when that decision was made. The dated record at d83419f was committed and pushed before classification. No new fit was run.

`python scripts/set_a/week5_resnet18/verify.py` replays `verification.json` from the committed records. The count and TopK means, seeds, epochs, rows, model identity and late declines are checked. `hub_verification.json` pins the input paths and original Hub SHA256s; normalize CRLF to LF when checking Git text snapshots. One pretrained model per epsilon supports descriptive trends, not training-seed inference. SAE seeds are not network-training replicates.

The diagnostic figure plots training radius horizontally and relative epoch 41–50 loss decline vertically, in percent. Dots are the two SAE seeds, lines their means. It does not show a finalized scientific outcome. Monica cleared this series for a preliminary AAAI set (a) paragraph beside ResNet-50 if classified by November 17. It remains one pretrained model per radius, not a training-seed replication.

The execution source archive used CRLF text. The verifier checks its recorded raw source hashes against both LF and CRLF forms of the pinned Git blobs and reports the matching form; no source-content difference is hidden by this normalization.

Run `python scripts/set_a/week5_resnet18/plot.py` after the verifier to regenerate the diagnostic figure.

## Classification, November 16, 2026

The unchanged within-series decision rule gives the count **not reproduced**, with R_P +0.00020 [-0.02203,+0.02243], and TopK **remains**, with R_P -0.02488 [-0.04730,-0.00247] and R_G -0.02632 [-0.04631,-0.00633]. `outcome.md` reports all intervals and the convergence diagnostic together. A separate SciPy regression agrees with the computed slopes and intervals. Run `python scripts/set_a/week5_resnet18/report.py` to replay it after the verifier.

`docs/prereg.md` records the November 7 capacity prediction, the measurement-before-cross-series-rule chronology, and the no-refit decision at commit d83419f2438c1c6ad771cb5b7faae49b2e4cb65e. No formal cross-series sign-difference or capacity-prediction outcome is assigned here; that rule remains week 6 A3. The diagnostic's original reference flag is preserved numerically, but mentor review resolved the follow-up without a new fit.
