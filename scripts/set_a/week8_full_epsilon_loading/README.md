# Opt-in full-epsilon checkpoint loading: local implementation proposal

Prepared December 3, 2026. **The extension remains unregistered and unapproved for measurement.** This folder resolves one coding blocker: the existing loader constructs integer L2 checkpoint names, whereas the proposed extension also needs fractional L2 labels and Linf labels in units of 1/255.

The smallest resolution is a separate opt-in loading/path API. Existing `week3_c6/set_a_stats.py`, `set_a_measure.py`, their four-point defaults, preprocessing, measurement settings, result paths and reports are unchanged. This implementation has no measurement CLI or full-series report, no dependency on PR #86, and no Hub-result writer.

## Interface and exact pins

`checkpoints.json` copies the exact 26 checkpoint filenames, SHA-256/size pins and radius units from the local full-epsilon proposal, at model-repository revision `3f04ac96136001cfe402022100728124cbe3fac5`. It is self-contained; another proposal branch is not needed to use or test the API. Checkpoint contents have not been downloaded or validated here.

`checkpoints.py` provides:

- `resolve(architecture, norm, epsilon_label, allow_extension=True)`: explicit decimal **filename-label** selection, restricted to those pins. Floats, fractions such as `"1/255"`, unlisted combinations and missing opt-in are rejected. Equivalent decimal strings select the manifest's exact filename: L2 `"1.0"` maps to `eps1.ckpt`; Linf `"1"` maps to `eps1.0.ckpt`.
- `Checkpoint.pixel_radius`: an exact `Fraction`. L2 label `"0.5"` is 1/2 in pixel coordinates; Linf label `"0.5"` is 1/510. No floating-point filename formatting is used.
- `reference_checkpoint` and `reference_path`: identify the same architecture/norm's zero and a proposed norm-qualified reference location. Linf and L2 zero files/hashes remain separate. These functions do not fetch a reference, copy an old value, choose a hardware-reuse policy or refit anything.
- `result_dir`: proposes `set_a_full_eps/<norm>/<architecture>/eps_<exact_label>/layer4`, disjoint from legacy `set_a_c6`. It creates no files or directories.
- `load_model(..., allow_extension=True)`: the only API that could download weights if deliberately called in future. It revalidates the selected pin, uses the exact repository revision, checks SHA-256 and size **before** deserialization, then follows the legacy CPU-load/fallback and strict torchvision state-loading convention. It reuses the existing prefix-removal helper. No image loading, normalization, activations, fit, reference measurement or result upload happens in this function.

The exact namespace and reference locations are implementation proposals for review, not an approval to use the extension. All four open protocol decisions remain open: inventory/zero confirmation, anchor/hardware reuse, reviewed implementation/output settings, and convergence handling. A future measurement adapter and Mahesh's reviewed dated registration must precede scientific fits. No additional norm, architecture, stage, radius, k value or sampling choice is introduced here.

## Focused validation and stopping point

From the repository root:

```bash
uv run pytest tests/test_set_a_extension_loading.py
uv run ruff check
```

The tests use tiny fabricated files and mocked download/model interfaces; they do not download real weights, access the Hub, import real Torch, or use a GPU. They cover the filename-format traps, Linf unit conversion, all 26 resolutions, namespace/reference isolation, unsupported combinations, explicit opt-in, tampered specifications, SHA failure before pickle loading, and legacy integer-L2 loading/four-point namespace behavior.

Stopping rule for this coding task: stop once those contracts and Ruff pass. A successful real-checkpoint deserialization, numerical equivalence, GPU operation and end-to-end full-grid measurement are **not** claimed by these tests. They require later reviewed access/execution. No scientific experiment, model/image download, registration edit or measurement-code change occurred here.
