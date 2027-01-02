# Inputs for Mahesh's Part 2 registration draft

December 13, 2026. AI-assisted working handoff for author and mentor review; not registration or authorization to run.

## Indranil's data-seen statement

Indranil confirmed that he has not seen results beyond those inspected in this chat. The recorded work has inspected the original four-point ImageNet L2 series for both architectures, their count/TopK values, norms, classifications and convergence diagnostics, and the four-point ImageNet Linf ResNet-18 series at 0, 1, 4 and 8/255, including the supplementary conditions/k values, norms and accuracies. Released checkpoint identities, model-card information and published clean accuracies have also been inspected.

No count, TopK or activation-norm measurement at the fourteen added points has been run or inspected in the recorded work: L2 radii 0.01, 0.03, 0.05, 0.1, 0.25 and 0.5 for each architecture, and Linf 0.5/255 and 2/255. Published model-card accuracy metadata is not being represented as unseen. This statement covers Indranil and the recorded assistant work, not the other authors' histories.

## Already citable inventory

PR #102, commit `68062af7f6a35a9a19bd57b9be18fab8e41b5098`:
`scripts/set_a/week9_full_epsilon_revision/checkpoint_inventory.csv` and `manifest.json`.
Those are the 26 pins Mahesh has independently matched to #88. The proposal preserves the original four-point analyses and treats the complete fresh series separately.

## Proposed execution platform

For each of the three fresh series, use the same exact platform throughout: NCSA, `NVIDIA A100 80GB PCIe`, Python 3.12.7, Torch 2.6.0+cu124 and torchvision 0.21.0+cu124, with TF32 off. Following the runtime repair, CPU import checks also report NumPy 1.26.4, Hugging Face Hub 0.36.2, PyArrow 16.1.0, Pillow 12.3.0, nnsight 0.3.7 and accelerate 1.15.0. These are proposed pins, not a statement that a real GPU/model/resource preflight has passed or that an allocation is guaranteed.

No new-radius measurement is authorized. The manifest remains non-executable until the registration, reviewed source and actual runtime are frozen. The final preflight must record all library versions, subset order, exact GPU, real checkpoint loading and resource behavior; any mismatch stops rather than selecting another GPU or changing the recipe.

## Execution source and reference paths

The separately prepared adapter in this folder uses main `39f96fc4efb1768305da903dd5b76fa0e1fe056f` as its inherited source. Its own reviewed commit must be cited after review; that main commit alone is not a full-series execution source. The adapter's proposal manifest intentionally has no approved execution or registration commit. Code may be frozen before registration, provided the later registration contains the identical reviewed source/config blobs.

Fresh zero references are `set_a_full_eps/l2/resnet18/eps_0/layer4/stats.json`, `set_a_full_eps/l2/resnet50/eps_0/layer4/stats.json`, and the exact Linf zero label resolved by the pinned loader under `set_a_full_eps/linf/resnet18/`. The loader's exact filename labels, not rounded floats, determine every path. The generated dry-run plans show those exact paths. Zero norm values and hashes cannot be supplied before measurement; they are pinned before any nonzero job uses them. Fitted-score normalization remains a separate analysis step.

## Decisions and remaining execution gates, updated December 14

1. Monica approved Part 2's three fresh same-platform secondary series, fresh-zero normalization, unchanged four-point primaries, linear slopes with log-radius slopes secondary, and descriptive-only shape analysis in Slack on December 13. The dated section is still not merged or executable registration here.
2. All four authors have supplied their own data-seen statements covering no added-radius count, TopK or activation-norm measurements. Ashlesha, Monica and Indranil explicitly include published model-card accuracy metadata in what they have seen. Mahesh's statement records the four-point series and Part 1's CIFAR-10 ResNet-50 clean accuracies in #101; this file does not add model-card viewing to his statement. Preserve each author's own wording in the dated section.
3. Review of this adapter, its actual frozen source and final launch-manifest hash, and the ImageNet GPU/runtime/resource preflight remain pending. The proposal manifest remains non-executable with source, registration and actual runtime fields unset.
4. Monica specified on #104 that every checkpoint with a published model-card clean accuracy is gated at one percentage point on the same 10,000-image subset: all 20 L2 checkpoints and Linf 0.5, 1, 2, 4 and 8/255. Linf zero has no published card value and is reported ungated. The local implementation reads the exact pinned card by filename, rejects a gap greater than one point before features/fits, and rechecks saved stats. This code still requires review; no additional-radius model has been loaded or measured.

Part 1 is separate: Ashlesha has confirmed its layer4, all 160,000 rows and Colab A100/Torch 2.11.0+cu130 platform. Those are not substitutions for the three Part 2 fresh-series pins.
