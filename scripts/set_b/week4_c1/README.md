# Week 4 C1: the count and the comparison statistic on set (b)

For each of set (b)'s twelve CIFAR-10 ResNet-18 models (training ε = 0, 0.01, 0.02, 0.03; three runs each), at the
deepest stage (layer4.1): the count (`src/iuha/measures/count.py`) and the comparison statistic
(`src/iuha/measures/comparison.py`), each in the three conditions (raw, global rescale, standardize), the TopK error
(`src/iuha/measures/topk.py`, standardize and global rescale), and the activation statistics. These are the values the
primary (C4) reads. `c1_measure.py` also measures C5's four earlier stages; their table is C5's.

A7's three NCSA ε = 0 controls are measured in the same setup, both as models alongside the twelve (rescaled to the T4
trio) and as the reference of a second rescale (to the NCSA trio, for C4's second baseline): see "NCSA controls" below.

## Values (layer4.1, global rescale to the T4 models)

Mean over the three runs (standard deviation in brackets). Every model's value is in `c1_values_t4_ref.md` and
`.csv`.

| Training ε | Count, raw | Count, rescale | Count, standardize | Comparison, raw = rescale | Comparison, standardize |
| --- | --- | --- | --- | --- | --- |
| 0 | 54.19 (0.62) | 54.34 (0.89) | 196.31 (4.07) | 195.39 (0.46) | 297.73 (4.11) |
| 0.01 | 181.13 (9.78) | 167.99 (8.08) | 517.01 (20.97) | 361.26 (3.46) | 612.89 (27.25) |
| 0.02 | 265.09 (23.28) | 243.12 (21.26) | 579.19 (23.53) | 422.63 (10.24) | 633.18 (7.28) |
| 0.03 | 311.38 (20.92) | 287.97 (20.96) | 609.91 (4.08) | 461.67 (12.73) | 651.59 (10.53) |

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
| 0 | 0.0207 (0.0005) | 0.0193 (0.0002) |
| 0.01 | 0.0700 (0.0062) | 0.0622 (0.0042) |
| 0.02 | 0.0833 (0.0070) | 0.0737 (0.0061) |
| 0.03 | 0.0912 (0.0013) | 0.0752 (0.0027) |

`topk.py` v2 (`topk.py 2026-11-03 v2`), its defaults: expansion 8, batch 4,096, Adam at 5e-4, AuxK, a unit-norm
decoder, and every fit run for all 50 epochs (`stop_early=False`, docs/prereg.md, November 5; each fit records the
epoch at which the 1 percent rule would have stopped). Clean inputs only, every image x position row (160,000), k = 8,
16 and 32, seeds 1001 and 1002 averaged. The global rescale uses the same clean reference norm as the count. Measured
on the same Colab A100-SXM4-80GB and torch (2.11.0+cu130) as the count, TF32 off; about 5 minutes per model. The
outcome is C4's.

## NCSA controls (A7)

A7's three ε = 0 models (`set_b_ncsa_controls/…`, training seeds 42–44), measured as the twelve.

**As models, rescaled to the T4 trio** (`c1_values_t4_ref.*`, group `ncsa`), side by side with the T4 ε = 0 models,
run i beside run i (the same training seed, 42 + i), as A7's dated section asks:

| Measure | T4 run 0 | NCSA run 0 | T4 run 1 | NCSA run 1 | T4 run 2 | NCSA run 2 |
| --- | --- | --- | --- | --- | --- | --- |
| Count, raw | 53.98 | 55.93 | 54.89 | 51.11 | 53.70 | 50.09 |
| Count, rescale | 54.35 | 55.83 | 55.24 | 51.46 | 53.45 | 50.73 |
| Count, standardize | 200.76 | 192.43 | 195.41 | 195.01 | 192.77 | 180.42 |
| Comparison, raw = rescale | 194.86 | 199.73 | 195.69 | 188.17 | 195.63 | 182.83 |
| Comparison, standardize | 296.54 | 294.75 | 302.31 | 297.14 | 294.36 | 279.17 |
| TopK k = 16, standardize | 0.0206 | 0.0208 | 0.0211 | 0.0205 | 0.0202 | 0.0193 |
| TopK k = 16, rescale | 0.0192 | 0.0205 | 0.0196 | 0.0190 | 0.0192 | 0.0181 |

The NCSA raw counts (50.09–55.93, mean about 52.4) bracket the T4 trio's (53.70–54.89); their TopK errors match
T4's (standardize 0.0207).

**As the reference, rescale to the NCSA trio** (`c1_values_ncsa_ref.*`, `c1_rescale_ncsa_ref.json`; Hugging Face
`week4_c1/ncsa_ref/`): the nine adversarial models and the three NCSA models, the rescale now bringing each model to
the NCSA trio's mean norm (4.9902, against the T4 trio's 5.0065, 0.33 percent lower). T4 is not part of this set: the
NCSA trio replaces it as the ε = 0 baseline. Standardize does not depend on the reference, so only the count's raw and
rescale and TopK's standardize and rescale were measured.

**Refit noise.** The `ncsa_ref` run refit every adversarial model's count and TopK, so the nine models' raw count and
TopK standardize values, which do not depend on the reference, were measured twice:
- the comparison statistic and the mean norms agree to 0.00 percent (the adversarial inputs, remade in each run,
  differ only at float precision);
- the raw count differs by 0.45 percent on average (absolute), at most 1.18 percent, with no direction (mean +0.12
  percent): the count's fits are seeded but not bit-reproducible on the GPU. The spread across the three runs at one
  ε is far larger: range over mean 10.2, 17.5 and 13.0 percent at ε = 0.01, 0.02 and 0.03 (standard deviation over
  mean 5.4, 8.8 and 6.7 percent);
- the TopK error at k = 16 (standardize) differs by 0.13 percent on average, at most 0.36 percent;
- the NCSA models' values are identical in the two files.

Each baseline's values come from its own run (`t4_ref` or `ncsa_ref`), so C4's two computations each use one
consistent set of P and G values.

## What is measured

**Models** (`algoverse-iua/week2-c1-checkpoints`, `model.pt`, the final epoch; training seed 42 + run):

| Group | Training ε | Path |
| --- | --- | --- |
| `t4` (registered ε = 0, week 2 C1) | 0 | `week2_c1/cifar10_resnet18/batch128/eps_0.0/run_<r>/model.pt` |
| `adversarial` (week 3 C2) | 0.01, 0.02, 0.03 | `set_b/cifar10_resnet18/batch128/eps_<ε>/run_<r>/model.pt` |
| `ncsa` (A7's controls) | 0 | `set_b_ncsa_controls/cifar10_resnet18/batch128/eps_0.0/run_<r>/model.pt` |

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
- rescale: each model's activations scaled to the mean norm of the three T4 ε = 0 models (or, with `--reference ncsa`,
  the three NCSA models), separately for clean and adversarial inputs. The reference norms are in
  `week4_c1/<reference>_ref/reference.json` on Hugging Face.
- standardize: each channel to zero mean and unit variance.

**Platform.** Every model was measured on a Colab A100 (NVIDIA A100-SXM4-80GB) with TF32 off
(`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`). Each result file records
the GPU and the torch version.

## Results on Hugging Face

`algoverse-iua/week2-c1-checkpoints`, under `week4_c1/<reference>_ref/<group>/eps_<ε>/run_<r>/<stage>/` (reference
`t4` or `ncsa`):

| File | What it holds |
| --- | --- |
| `stats_all.json` | activation statistics on clean (and adversarial) inputs; clean and adversarial accuracy |
| `count_<condition>.json` | the count, the clean and adversarial means, every fit's record, the seeds, the reference norms |
| `comparison_<condition>.json` | the comparison statistic, clean and adversarial |
| `topk_<condition>.json` | the TopK error at k = 8, 16, 32 (standardize, rescale), every fit's record with its per-epoch losses and rule epoch, the reference norm |

Also `week4_c1/norms/` (each reference model's mean norms) and `week4_c1/<reference>_ref/reference.json`.

## Files here

| File | What it is |
| --- | --- |
| `c1_measure.py` | measures and uploads; `--report` collects the results into the table |
| `c1_values_t4_ref.csv` | every model and condition at layer4.1: count (and its clean and adversarial means, each fit), comparison (clean and adversarial), TopK error at k = 8, 16, 32, and the rescale's inputs (reference norm, the model's own norm and scale factor, clean and adversarial) |
| `c1_values_t4_ref.md` | count, comparison and TopK error at k = 16, as a table |
| `c1_rescale_t4_ref.json` | the global rescale's inputs: the reference norms per stage, the three T4 models' norms they average, every model's norms and scale factors (reference / own) |
| `c1_values_ncsa_ref.csv`, `.md`, `c1_rescale_ncsa_ref.json` | the same with the rescale to the NCSA trio (the nine adversarial and the three NCSA models) |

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

A7's controls, in the same setup:

```bash
python scripts/set_b/week4_c1/c1_measure.py --groups ncsa --stages layer4.1 --topk
python scripts/set_b/week4_c1/c1_measure.py --groups ncsa adversarial --reference ncsa --stages layer4.1 --topk
```

The table (no GPU):

```bash
uv run --with huggingface_hub python scripts/set_b/week4_c1/c1_measure.py --report --stages layer4.1
uv run --with huggingface_hub python scripts/set_b/week4_c1/c1_measure.py --report --stages layer4.1 --reference ncsa
```

Options: `--groups` (t4, adversarial, ncsa), `--stages`, `--conditions`, `--epsilons`, `--reference` (t4 or ncsa), `--topk`,
`--work` (outside the repository: the authors' code, CIFAR-10), `--out`.