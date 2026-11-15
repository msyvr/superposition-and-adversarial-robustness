# Week 5: ImageNet ResNet-18 records — outcome pending convergence review

The four released MadryLab L2 checkpoints (epsilon 0, 1, 3, 5) were measured using Ashlesha's unmodified set (a) script at c71cbcd, with --arch resnet18 and the fixed 10,000-image subset. Count uses the original settings; TopK uses 490,000 rows, seeds 1001/1002 and all 50 epochs, stop_early=False. Every saved record has TF32 off. All 24 records byte-matched the Hub at the pinned revision in `hub_verification.json`.

The original NCSA job 12338763 was preempted and resumed under its original ID. Completed result files were reused; the final 3m38s attempt alone is not the series' total runtime. `scheduler_history.txt` preserves both scheduler attempts. `execution_manifest.json` describes the last process start, not every file's GPU. Individual records carry their own GPU metadata, including H100 and L40S. The source hashes and pinned model revision are retained.

Before interpreting an outcome, the existing k=16 epoch 41–50 late-decline comparison gives:

| Condition | Epsilon range / mean seed spread | Set (b) reference | Reaches reference |
| --- | --- | --- | --- |
| standardize |8.604|17.0|no|
| rescale |9.946|5.9|yes|

Absolute declines are about 0.76–0.88 percent; the large ratio partly reflects a very small seed spread. These reference values are the already-used rounded set (b) ratios, not a newly chosen criterion. Under that reading the rescaled condition calls for mentor review of a refit before the ResNet-18 outcome is finalized. No new fit or outcome classification is included here.

`python scripts/set_a/week5_resnet18/verify.py` replays `verification.json` from the committed records. The count and TopK means, seeds, epochs, rows, model identity and late declines are checked. `hub_verification.json` pins the input paths and original Hub SHA256s; normalize CRLF to LF when checking Git text snapshots. One pretrained model per epsilon supports descriptive trends, not training-seed inference. SAE seeds are not network-training replicates.

The diagnostic figure plots training radius horizontally and relative epoch 41–50 loss decline vertically, in percent. Dots are the two SAE seeds, lines their means. It does not show a finalized scientific outcome. This series belongs to the full paper, not the AAAI short paper.

The execution source archive used CRLF text. The verifier checks its recorded raw source hashes against both LF and CRLF forms of the pinned Git blobs and reports the matching form; no source-content difference is hidden by this normalization.

Run `python scripts/set_a/week5_resnet18/plot.py` after the verifier to regenerate the diagnostic figure.
