# Week 4 C2: the manipulation check

Did adversarial training take? PGD-20 accuracy at ℓ∞ ε = 0.03 on the CIFAR-10 test set for every set (b) model.
The check passes if the ε = 0.03 models' mean exceeds the ε = 0 models' mean by at least 20 points (a convention;
`docs/prereg.md`, "Manipulation check, week 4"). If it fails, the set is retrained before any measure is read.

## Result: passed

| Training ε | Run 0 | Run 1 | Run 2 | Mean PGD-20 | Mean clean |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.00 | 0.00 | 0.00 | 0.00 | 88.95 |
| 0.01 | 25.06 | 23.95 | 24.70 | 24.57 | 84.51 |
| 0.02 | 34.18 | 34.56 | 34.43 | 34.39 | 80.91 |
| 0.03 | 37.45 | 37.26 | 37.16 | 37.29 | 78.15 |

Accuracies in percent. Difference, ε = 0.03 over ε = 0: **+37.29 points** (needs at least 20): **passed**.
Robust accuracy rises with the training ε while clean accuracy falls; the three runs at each ε agree within about
one point.

## Files

| File | What it is |
| --- | --- |
| `manipulation_check.py` | the check: loads the 12 models, attacks each, writes the two files below |
| `manipulation_check.json` | every model's clean and PGD-20 accuracy, the two means, the difference, pass or fail, the attack settings, GPU and versions |
| `manipulation_check.md` | the table above and the verdict |

## Models

| Training ε | Runs (training seeds 42, 43, 44) | Hugging Face path (`algoverse-iua/week2-c1-checkpoints`) |
| --- | --- | --- |
| 0 | 0, 1, 2 | `week2_c1/cifar10_resnet18/batch128/eps_0.0/run_<i>/model.pt` (Kaggle T4, week 2 C1) |
| 0.01, 0.02, 0.03 | 0, 1, 2 | `set_b/cifar10_resnet18/batch128/eps_<ε>/run_<i>/model.pt` (NCSA, the launch kit, week 3 C2) |

Each is `model.pt`, the final epoch. The script stops before attacking anything if any of the 12 is missing.

## The attack

Bereska et al.'s code at commit `acd8e77`: their model loading, test loader and `evaluate_model_performance`, with
their PGD settings (ℓ∞, step 2/255, random start) and 20 steps instead of their default 10. Every model's attack
starts from the same random seed (0). All 10,000 test images; TF32 off. Clean accuracy is measured in the same
pass, with no perturbation.

The task specifies only "PGD-20"; the step size and random start are the authors' own, so the attack is their PGD
with more steps.

## Running it

From the repository root, on a machine with a GPU, with `HF_TOKEN` set:

```bash
uv run --with torchvision --with nnsight --with huggingface_hub python scripts/set_b/week4_c2/manipulation_check.py
```

On Kaggle (GPU T4, Internet on, the `HF_TOKEN` secret attached): clone the repository, then
`pip install -q nnsight && python scripts/set_b/week4_c2/manipulation_check.py`. It takes roughly half an hour on a
T4 and writes the two result files next to the script. Options: `--work` (where the authors' code and CIFAR-10
go, outside the repository) and `--out`.
