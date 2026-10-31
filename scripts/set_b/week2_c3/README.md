## C3 · The count autoencoder

**What:** `src/iuha/measures/count.py`, the one count implementation every later task calls, run on the three
ε = 0 models at `layer4.1` in three conditions.

**Contract**

| Part | Implementation |
| --- | --- |
| Input | activations `[images, channels, positions]`; a toy code has one position |
| Evaluation mode | `load_for_measurement` calls `model.eval()`; `extract_activations` asserts no module is training |
| Autoencoder | tied weights, ReLU, ℓ1 λ = 0.1 (mean over batch and atoms, as the authors), expansion 4 (dictionary size an argument; 200 for the toy), Adam 1e-3, batch 128, up to 800 epochs, patience 50 (an argument) |
| Best state | `copy.deepcopy` (the authors' `.copy()` follows the live weights) |
| Seeds and samples | the autoencoder seed seeds torch and the draw of 10,000 fitting rows from all rows of the 10,000 images |
| Count | exp(entropy) of the atoms' share of total activation, over all images, summed over positions (the authors' 1e-10 smoothing) |
| Mean activation norm | mean ℓ2 norm over all image × position rows, for clean and adversarial inputs separately |
| Standardization | per-channel mean and standard deviation over all measurement rows (constant channels set to 0) |
| Fits per model and condition | clean at s1, s2; adversarial at s1, s2, which at ε = 0 become s3, s4 on the clean activations; model count = mean of the clean and adversarial means; every fit recorded |

Autoencoder seeds: s1–s4 = 1001, 1002, 1003, 1004.

**Other differences from the authors' `train_sae`:** trained on the GPU when available (theirs on the CPU);
shuffling with `torch.randperm` instead of a `DataLoader` (same procedure, faster); no "dictionary ≥ channels"
check, so the toy's 200 atoms work at any width.

**Files**

| File | Role |
| --- | --- |
| `src/iuha/measures/count.py` | the implementation |
| `tests/test_count.py` | 15 tests (`pytest -q tests/test_count.py`) |
| `week2-c3.ipynb` | cell 1 `count.py`, cell 2 the layer4.1 run (36 fits) |

**Run at layer4.1:** the same 10,000 test images as C2 (checked by fingerprint); conditions raw, global
rescale (to the mean activation norm of the three models, saved as the reference norm), and per-channel
standardized; 3 models × 3 conditions × 4 fits = 36 fits. Outputs on Hugging Face under
`week2_c3/cifar10_resnet18/batch128/eps_0.0/`: `layer4.1_reference_norm.json`,
`run_N/layer4.1/{raw,rescale,standardize}.json`, `c3_layer4.1_counts.{md,csv}`.
4 of the 12 standardized fits reached the 800-epoch cap (best epochs 780–799), which the contract allows.

**Code version of these results:** The 12 result files were produced by count.py 2026-10-24 v1 (each JSON’s version field), the version at commit <6bd352c>. The notebook and src/iuha/measures/count.py now hold v2, which adds a default-config fix, an unused-variable fix, a ValueError when no epoch improves (NaN loss), a round-off tolerance in the constant-channel guard and an extra checksum field. None of these changes the path these fits took, so the results were not rerun. count.py v2 does not change the results: the computation that produced these counts is identical in v1 and v2.