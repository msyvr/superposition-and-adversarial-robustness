# Full-epsilon ImageNet extension: proposal for review

Prepared **December 3, 2026**. **Not registered, not approved to run.** This folder packages the longer-version proposal; it does not change `docs/prereg.md`, measurement code, settings or results. Mahesh's formal dated section must be reviewed and committed before the additional checkpoints are measured, using the actual registration date. December 7 and 8 are planning targets, not claimed preparation or registration dates.

The question is whether filling the released epsilon grid changes the sparse four-point within-series trends or exposes curvature. This checks what the activation measures read under the global scale control. It does not establish that learned feature geometry causes robustness.

## Inventory and inherited measurement contract

`proposal_manifest.json` is self-contained: all 26 exact checkpoint filenames, expected SHA-256 hashes, model-repository revision, radius labels, units, anchor/addition roles and settings are included. These are metadata pins; no checkpoint contents were downloaded or verified here.

| Series | Full grid | Additions | Zero reference |
| --- | --- | --- | --- |
| ImageNet ResNet-18, L2 | 0, 0.01, 0.03, 0.05, 0.1, 0.25, 0.5, 1, 3, 5 | Six intermediate radii | Its own L2 epsilon-zero model |
| ImageNet ResNet-50, L2 | Same ten radii | Six intermediate radii | Its own L2 epsilon-zero model |
| ImageNet ResNet-18, Linf | File labels 0, 0.5, 1, 2, 4, 8, divided by 255 | 0.5/255 and 2/255 | Its own Linf epsilon-zero model |

The model repository is `madrylab/robust-imagenet-models`, revision `3f04ac96136001cfe402022100728124cbe3fac5`. The pinned model card explicitly labels Linf radii as numerators over 255. The Linf and L2 zero checkpoint files have different hashes; they must not be silently substituted. The four planned Linf anchors remain subject to the owner's confirmation in D1.

Use the existing 10,000-image ImageNet subset, ten images per class, seed 2001, pinned dataset revision and exact CSV/ordered-ID hashes. Preprocessing remains RGB, resize 256, center crop 224, conversion to `[0,1]`, then ImageNet channel normalization. Measure clean inputs at `layer4`, 49 positions per image, all 490,000 rows. The manifest records the full preprocessing and source pins.

Preserve count.py's lambda 0.1 and other defaults: raw P, global-rescale G, standardized supplementary. Preserve TopK's reviewed `k = 8, 16, 32` execution defaults with **k = 16 primary**, standardized P and globally rescaled G, all 50 epochs and `stop_early=False`. SAE seeds 1001 and 1002 are averaged within a network; they are not training-seed replicates. No new row sampling is proposed. TF32 stays off.

## Primary results and prospective secondary extension

The original four-point, linear-epsilon records and their chronology remain primary relative to this extension. ResNet-18 retains #78's **preliminary within-series** status; this proposal does not relabel it as training-seed replication. The existing ResNet-50 #54 and ResNet-18 #78 results, #78's no-refit decision after seeing TopK values, public checkpoint accuracies, and the current model metadata have already been seen. No additional-radius count, norm or TopK measurement was inspected during this preparation. All authors must disclose any such exposure before registration.

Report full-series linear-epsilon slopes as secondary, including zero. The live longer-version plan also specifies secondary natural-log-epsilon fits for **all three full series**, excluding zero while retaining each series' epsilon-zero normalization:

| Fit | Observations | Residual t-interval df |
| --- | --- | --- |
| Each full L2 series, linear | 10 | 8 |
| Each full L2 series, log epsilon | 9 | 7 |
| Full Linf series, linear | 6 | 4 |
| Full Linf series, log epsilon | 5 | 3 |

Normalize P and G separately by their own series' epsilon-zero scores. Report P, G and paired per-network P-G slopes with the inherited 95% t intervals, plus every per-radius value. These intervals describe regression residual spread across released networks/radii, not network-training replication or a causal population effect. Do not pool architectures or threat norms. Formal cross-series sign calls remain governed by the separately reviewed rule; the extension does not replace or revise it.

## Four unresolved review decisions

| ID | Proposed choice needing review |
| --- | --- |
| D1 | Exact filename/radius/unit inventory and the separate Linf zero/reference; confirm the four planned Linf anchors. |
| D2 | Reuse the unchanged measured L2 anchors and original reference values while recording old/new GPU and software metadata; do not silently refit anchors or replace zero baselines. |
| D5 | Reviewed float-safe, norm-aware implementation, pins, hardware and a separate norm-qualified output namespace. Current code and PR #86 do not implement the fractional/full-norm extension. |
| D6 | Prospectively settle how the existing late-decline diagnostic and any required follow-up apply to the added radii. An earlier endpoint no-refit decision does not settle a new convergence flag. |

These remain **unapproved proposals**. All-k execution and Linf log fits are resolved inherited plan scope, not new approval gates. Existing full-size set (b) work does not require a sampled-row code change or new sampling dated section, and the current plan adds no ReLU/dead-channel launch prerequisite.

The final extension summary must pin each old/new input record, its SHA-256, the output Hub revision, hardware/software and mean norms. Preserve original records; use the proposed norm-qualified output namespace only after review. Stop at the fourteen predefined additions. Hash/subset/reference mismatches stop the affected run. Missing or failed fits leave the extension incomplete; there is no fallback model, radius expansion, favorable-sign stopping or selective omission.

## Offline validation

From the repository root:

```bash
uv run python scripts/set_a/week8_full_epsilon_protocol/validate.py
uv run python scripts/set_a/week8_full_epsilon_protocol/check_cases.py
```

Only Python's standard library and local Git objects are used. The validator checks 26 unique paths and hashes, 14 additions, complete radius grids, Linf unit conversion, norm-specific zero files, fit sizes/df and exclusion of zero from log fits. It checks inherited count/TopK defaults and the subset against exact Git blobs from main `9214f820005753f5d75a84bdee2cb63fcee39c01`, using `source_pins.json`, independently of checkout line endings or working directory. If that historical commit is absent from a shallow clone, the source check fails rather than downloading anything.

`validation.json` records the offline check. `focused_checks.json` records eight rejected invalid proposals, covering duplicate pins, radius units, the anchor/addition split, zero in log fits, k scope, false execution authorization and changed historical source hashes. These checks do **not** verify checkpoint contents, authorize execution, access the network, load images/models or run scientific fits. `protocol_proposal.txt` contains the full prose inventory; `model_card_source.json` preserves the exact small pinned public source text (JSON-encoded for portable line endings) for the released grids and Linf units.
