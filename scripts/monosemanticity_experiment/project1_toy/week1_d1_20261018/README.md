# D1 · Architecture from stage widths

Determine which ResNet architecture the Gorton & Lewis robust models ("Set (a)") actually are, by measuring the stage widths of the released checkpoints.

## Why this task exists

Gorton & Lewis contradict themselves about the model they used:

- **§4.1.1** says they used *"robust ResNet18s trained on ImageNet … from Salman et al. [2020]"*.
- **§4.1.2** says the four residual stages (conv2_x–conv5_x) *"produce 256-, 512-, 1024-, and 2048-dimensional feature maps"*.

Those widths belong to **ResNet-50**. A ResNet-18 produces 64, 128, 256 and 512. Salman et al. released both architectures, so we measure the checkpoints instead of trusting either sentence.

## Decision rule

| If the stated widths match… | Then |
|---|---|
| 256 → 2048 (ResNet-50) | Set (a) is **ResNet-50**. Record that ResNet-18 checkpoints also exist. |
| 64 → 512 (ResNet-18) | Set (a) is **ResNet-18**. Post it, since the proposal assumed otherwise. |

## Source checkpoints

- Repository: [`madrylab/robust-imagenet-models`](https://huggingface.co/madrylab/robust-imagenet-models) (MIT license, ungated)
- Available files: `resnet18_l2_eps{0,1,3,5}.ckpt` and `resnet50_l2_eps{0,1,3,5}.ckpt`
- Checked: `resnet18_l2_eps0.ckpt` and `resnet50_l2_eps0.ckpt`. The architecture is the same at every epsilon, so one per architecture is enough.

## Method

`d1_stage_widths.py` does the following for each architecture:

1. Downloads the checkpoint with `huggingface_hub.hf_hub_download`.
2. Opens it with `torch.load(path, map_location="cpu", weights_only=False)` and takes `ckpt["model"]`.
3. Keeps only the keys that start with `module.model.` and strips that prefix. This drops the robustness library's `attacker` and `normalizer` entries.
4. Loads the weights into the matching torchvision model (`resnet18()` or `resnet50()`) with `strict=True`, so any architecture mismatch raises an error.
5. Passes a dummy `1×3×224×224` input through the stem and `layer1`–`layer4`, and records each stage's output channel count.
6. Compares the measured widths with the widths stated in the paper and writes the results to JSON.

## Compute
It runs on CPU in about a minute; most of that time is the checkpoint downloads. No GPU or Hugging Face login is needed. To check a different checkpoint, change `EPS` at the top of the script.

**Output:** `widths.json`, which holds the paper's stated widths, the measured widths per checkpoin.

## Results

Both checkpoints loaded into their torchvision models with `strict=True` and no errors.

| Source | layer1 (conv2_x) | layer2 (conv3_x) | layer3 (conv4_x) | layer4 (conv5_x) | Matches paper |
|---|---|---|---|---|---|
| Gorton & Lewis §4.1.2 (stated) | 256 | 512 | 1024 | 2048 | — |
| `resnet18_l2_eps0.ckpt` | 64 | 128 | 256 | 512 | No |
| `resnet50_l2_eps0.ckpt` | 256 | 512 | 1024 | 2048 | **Yes** |

## Conclusion

**Set (a) is ResNet-50**, as the proposal assumed.
- The widths in Gorton & Lewis (256/512/1024/2048) can only be produced by the ResNet-50 checkpoints. They are the dimensions the SAEs were trained on, so they are the more concrete evidence. The word "ResNet18" in §4.1.1 is inconsistent with the paper's own widths.
- **ResNet-18 checkpoints also exist** (`resnet18_l2_eps{0,1,3,5}.ckpt`) in the same repository, and they load cleanly the same way. If the authors confirm they really used ResNet-18, switching only means changing the architecture in the script.


## Files

| File | Purpose |
|---|---|
| `track-d1.ipynb` | Loads the checkpoints, measures the stage widths, writes the JSON |
| `widths.json` | Measured widths |
| `README.md` | This note |
