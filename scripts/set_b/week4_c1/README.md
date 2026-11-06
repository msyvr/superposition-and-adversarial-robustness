# Week 4 C1: the count and the comparison statistic on set (b)

For each of set (b)'s twelve CIFAR-10 ResNet-18 models (training ε = 0, 0.01, 0.02, 0.03; three runs each), at the
deepest stage (layer4.1): the count (`src/iuha/measures/count.py`) and the comparison statistic
(`src/iuha/measures/comparison.py`), each in the three conditions (raw, global rescale, standardize), the TopK error
(`src/iuha/measures/topk.py`, standardize and global rescale), and the activation statistics. These are the values the
primary (C4) reads. `c1_measure.py` also measures C5's four earlier stages; their table is C5's.

**Still to come in C1:** A7's three NCSA ε = 0 controls, measured in this same setup (waiting for their final paths).

## Values (layer4.1, global rescale to the T4 models)

Mean over the three runs (standard deviation in brackets). Every model's value is in `c1_values_t4_ref.md` and
`.csv`.

| Training ε | Count, raw | Count, rescale | Count, standardize | Comparison, raw = rescale | Comparison, standardize |
| --- | --- | --- | --- | --- | --- |
| 0 | 54.19 (0.62) | 54.35 (0.90) | 196.31 (4.07) | 195.39 (0.46) | 297.74 (4.11) |
| 0.01 | 181.13 (9.78) | 167.99 (8.08) | 517.01 (20.97) | 361.26 (3.46) | 612.89 (27.25) |
| 0.02 | 265.09 (23.28) | 243.12 (21.25) | 579.19 (23.53) | 422.63 (10.24) | 633.19 (7.29) |
| 0.03 | 311.38 (20.91) | 287.97 (20.96) | 609.91 (4.07) | 461.66 (12.73) | 651.59 (10.53) |

Checks:
- The comparison statistic is identical in raw and rescale for every model, as it must be by construction.
- The ε = 0 raw counts (53.70–54.89) agree with P5's count at c = 1 (54.59), which used one of these models.
- The ε = 0.03 raw counts sit just below C3's clean-input counts, since a model's count averages its clean and
  adversarial fits.

## TopK error (layer4.1)

The TopK error at k = 16 (fraction of variance unexplained), mean over the three runs (standard deviation in brackets).
k = 8 and 32 are in `c1_values_t4_ref.csv`.

| Training ε | Standardize (P) | Global rescale (G) |
| --- | --- | --- |
| 0 | 0.0206 (0.0005) | 0.0193 (0.0002) |
| 0.01 | 0.0700 (0.0062) | 0.0622 (0.0042) |
| 0.02 | 0.0833 (0.0070) | 0.0737 (0.0062) |
| 0.03 | 0.0912 (0.0013) | 0.0752 (0.0026) |

`topk.py` v2 (`topk.py 2026-11-03 v2`), its defaults: expansion 8, batch 4,096, Adam at 5e-4, AuxK, a unit-norm
decoder, and every fit run for all 50 epochs (`stop_early=False`, docs/prereg.md, November 5; each fit records the
epoch at which the 1 percent rule would have stopped). Clean inputs only, every image x position row (160,000), k = 8,
16 and 32, seeds 1001 and 1002 averaged. The global rescale uses the same clean reference norm as the count. Measured
on the same Colab A100-SXM4-80GB and torch (2.11.0+cu130) as the count, TF32 off; about 5 minutes per model. The
outcome is C4's.

## What is measured

**Models** (`algoverse-iua/week2-c1-checkpoints`, `model.pt`, the final epoch; training seed 42 + run):

| Group | Training ε | Path |
| --- | --- | --- |
| `t4` (registered ε = 0, week 2 C1) | 0 | `week2_c1/cifar10_resnet18/batch128/eps_0.0/run_<r>/model.pt` |
| `adversarial` (week 3 C2) | 0.01, 0.02, 0.03 | `set_b/cifar10_resnet18/batch128/eps_<ε>/run_<r>/model.pt` |
| `ncsa` (A7's controls, to come) | 0 | `set_b_ncsa_controls/cifar10_resnet18/batch128/eps_0.0/run_<r>/model.pt` |

**Inputs.** 10,000 CIFAR-10 test images in a fixed order (seed 42, as C2 and C3), loaded with Bereska et al.'s code at
`acd8e77`. Adversarial inputs for an ε > 0 model come from its own training attack (their PGD: 10 steps, step 2/255,
random start) at its own ε, from one fixed seed (0) for every model. At ε = 0 the adversarial inputs equal the
clean ones.

**Activations.** layer4.1's output, as image × position rows (512 channels, 4 × 4 positions).

**The count.** Four autoencoder fits per model and condition (`count.measure_count`, `config.toml [seeds]
autoencoder`):
- clean inputs, seeds 1001 and 1002;
- adversarial inputs, seeds 1001 and 1002; at ε = 0, seeds 1003 and 1004 on the clean activations.

The model's count is the mean of its clean mean and its adversarial mean.

**The comparison statistic** (`comparison.model_comparison`). Computed on the clean and the adversarial activations;
the model's value is the mean of the two.

**Conditions.**
- raw: the activations as they are.
- rescale: each model's activations scaled to the mean norm of the three T4 ε = 0 models, separately for clean and
  adversarial inputs. The reference norms are in `week4_c1/t4_ref/reference.json` on Hugging Face.
- standardize: each channel to zero mean and unit variance.

**Platform.** Every model was measured on a Colab A100 (NVIDIA A100-SXM4-80GB) with TF32 off
(`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`). Each result file records
the GPU and the torch version.

## Results on Hugging Face

`algoverse-iua/week2-c1-checkpoints`, under `week4_c1/t4_ref/<group>/eps_<ε>/run_<r>/<stage>/`:

| File | What it holds |
| --- | --- |
| `stats_all.json` | activation statistics on clean (and adversarial) inputs; clean and adversarial accuracy |
| `count_<condition>.json` | the count, the clean and adversarial means, every fit's record, the seeds, the reference norms |
| `comparison_<condition>.json` | the comparison statistic, clean and adversarial |
| `topk_<condition>.json` | the TopK error at k = 8, 16, 32 (standardize, rescale), every fit's record with its per-epoch losses and rule epoch, the reference norm |

Also `week4_c1/norms/` (each reference model's mean norms) and `week4_c1/t4_ref/reference.json`. A7's second primary
(rescale to the NCSA trio) will go under `week4_c1/ncsa_ref/`.

## Files here

| File | What it is |
| --- | --- |
| `c1_measure.py` | measures and uploads; `--report` collects the results into the table |
| `c1_values_t4_ref.csv` | every model and condition at layer4.1: count (and its clean and adversarial means, each fit), comparison (clean and adversarial), TopK error at k = 8, 16, 32, and the rescale's inputs (reference norm, the model's own norm and scale factor, clean and adversarial) |
| `c1_values_t4_ref.md` | count, comparison and TopK error at k = 16, as a table |
| `c1_rescale_t4_ref.json` | the global rescale's inputs: the reference norms per stage, the three T4 models' norms they average, every model's norms and scale factors (reference / own) |

## Running it

On a GPU, from the repository root, with `HF_TOKEN` set. Finished results are skipped, so a rerun picks up where it
stopped.

```bash
uv run --with torchvision --with nnsight --with huggingface_hub \
    python scripts/set_b/week4_c1/c1_measure.py --groups t4 adversarial --stages layer4.1
```

The TopK error, on the same GPU (finished count and comparison files are skipped; no attack is run for TopK alone):

```bash
python scripts/set_b/week4_c1/c1_measure.py --groups t4 adversarial --stages layer4.1 --topk
```

A7's controls, when available, in the same setup:

```bash
python scripts/set_b/week4_c1/c1_measure.py --groups ncsa --stages layer4.1 --topk
python scripts/set_b/week4_c1/c1_measure.py --groups ncsa adversarial --reference ncsa --stages layer4.1 --topk
```

The table (no GPU):

```bash
uv run --with huggingface_hub python scripts/set_b/week4_c1/c1_measure.py --report --stages layer4.1
```

Options: `--groups` (t4, adversarial, ncsa), `--stages`, `--conditions`, `--epsilons`, `--reference` (t4 or ncsa), `--topk`,
`--work` (outside the repository: the authors' code, CIFAR-10), `--out`.
