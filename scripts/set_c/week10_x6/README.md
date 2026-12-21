# X6 on CIFAR-100 projected features

On these two checkpoints the model with higher previously observed class consistency (NCL) had higher normalized TopK reconstruction error. The December 5 section of `docs/prereg.md` predicted lower error under both controls. Both reader seeds went in the opposite direction at k = 16. NCL's error was also higher at k = 8 and 32. The effective count rose under the rescale as well as on the raw features. There was no directional prediction for the count or raw error.

| Condition | CL error | NCL error | NCL − CL | CL count | NCL count |
|---|---:|---:|---:|---:|---:|
| Standardized | 0.18554 | 0.28179 | +0.09625 | 96.07 | 227.84 |
| Rescaled | 0.18531 | 0.26710 | +0.08178 | 94.84 | 221.79 |
| Raw | 0.18531 | 0.26733 | +0.08202 | 94.84 | 221.55 |

Each entry is a mean over seeds 1001 and 1002. The two models used the same 5,000 held-out training images in the same order, each yielding one 256-dimensional vector. Each count fit used all 5,000 rows with a 1,024-atom tied dictionary. TopK used 2,048 latents. Each epoch used all 5,000 rows in two batches (4,096 and 904), giving 100 optimizer steps per fit over 50 epochs. This compares early training. Whether longer training would change the contrast remains untested. The CL mean norm of 5.45173 set the reference for both models. CL was unchanged and NCL was multiplied by 1.43943.

## Interpretation

The earlier class-consistency readings were already known. These are the released predecessor checkpoints, one per condition. The two reader seeds measure fitting variation only. CL produces signed values and NCL ends with a ReLU. NCL had 24 constant channels in this sample and CL had none. These differences prevent attributing the contrast to class purity alone. At k = 16 training losses still declined by about 14–15% from epoch 41 to 50. Interpret the result at the fixed training budget. All dead fractions and late declines are in [diagnostics.md](diagnostics.md).

## Before fitting

The common measurement pipeline was frozen at [9a8d18e](https://github.com/msyvr/superposition-and-adversarial-robustness/commit/9a8d18e1c513e057928ce33830bb4ba312ad61eb) in the shared repository. The count and TopK files match that commit after LF normalization. The hook reads the native 256-dimensional projection returned by each model, including NCL's final ReLU. The checkpoint hashes, sample-order hash, extraction settings and fit settings are in [evidence.json](evidence.json).

The original packet was pinned in the separate local execution repository at commit `c05298ad5896d57aea52d0e2fd255973bc3d8dfb` on December 19, 2026 at 17:02:31 CST, before the first NCSA submission at 17:14:51 CST. Its commit time is a local record. The December 20 correction replaced Windows separators in two input pin files and refreshed the dependent metadata before job 13348907 was submitted at 15:03:16 CST. The checkpoint bytes, ordered sample, feature recipe and measurement code stayed fixed.

[x6_revision.json](x6_revision.json) records both versions. Replay recomputes both packet hashes from their 17 file digests and both source-manifest hashes from their 51 entries. The input checker rewrote the readiness report immediately before extraction. The two report files differ only in the check timestamp. The runtime hash in evidence.json corresponds to that later report. The original manifest retains the recorded file order. The revised one sorts by relative path. These records allow checking the digest chains without distributing the execution bundle. They cannot independently authenticate a local timestamp or reconstruct the source files from hashes.

## Verify the saved measurements

Run from the repository root with Python 3.11 or later.

```sh
python scripts/set_c/week10_x6/replay.py
uv run pytest tests/test_x6_saved_readout.py -q
```

The replay verifies the record hashes (LF), checkpoint identities, CL reference, seed pairing, count and TopK settings, 12 count fits, 36 TopK histories, and every difference in [paired.csv](paired.csv). It writes only to standard output. The original readout script is [readout.py](readout.py). Diagnostics and paired differences are in [summary.json](summary.json). A source manifest digest, the two checkpoint hashes, the sample-order digest, feature hashes and runtime are in [evidence.json](evidence.json).

The first attempt stopped during CUDA initialization. The second stopped before fitting because Windows separators prevented the Linux loader from recognizing the NCL filename and selecting its final ReLU. The successful job extracted both models again from the same pinned files using portable paths. No partial features from the failed attempts were used. The hardware was an H100 with TF32 off. This folder verifies saved measurements. Training weights, inputs and feature tensors are excluded. Re-extraction and refitting require the original inputs and the separately frozen execution bundle.
