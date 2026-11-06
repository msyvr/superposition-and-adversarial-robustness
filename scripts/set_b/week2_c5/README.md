# Week 2 C5: A100 launch kit

Trains set (b)'s adversarial models on the A100: ResNet-18 on all ten CIFAR-10 classes with Bereska et al.'s
code (pinned to `acd8e77`), ℓ∞ ε in {0.01, 0.02, 0.03}, runs 0, 1, 2 (training seeds 42, 43, 44), 200 epochs,
batch 128. Ready before approval, because the machine's clock starts at approval. The ε = 0 models were trained
on Kaggle in week 2 C1.

## What it does

- **Three runs at once, from the config.** `launch_a100.py` reads `a100.toml`, skips runs whose `model.pt` is
  already on Hugging Face, and keeps three runs going on the one GPU until the grid is done.
- **A checkpoint every 10 epochs, copied to Hugging Face.** Through `ckpt_train.py`, under
  `set_b/cifar10_resnet18/batch128/eps_<ε>/run_<i>/`, with the run's log beside each checkpoint. A stopped run
  resumes from its newest checkpoint when the launcher is started again.
- **One log line per epoch:** training loss, validation loss and accuracy (the authors' pass over the 10,000 test
  images), and **clean and PGD accuracy on 1,000 fixed test images** (the first 1,000 of the C2/C3 image order,
  seed 42), plus the learning rate and seconds. The authors' PGD accuracy on all 10,000 test images after every
  epoch is skipped (`per_epoch_adv_eval = false`, below).

## Files

| File | What it is |
| --- | --- |
| `a100.toml` | the settings: ε, runs, three at a time, training, monitor, storage |
| `launch_a100.py` | prepares once (authors' code at the pinned commit, CIFAR-10 from Hugging Face), then runs the grid three at a time |
| `train_one.py` | one run: the authors' configuration, the 1,000-image monitor, checkpoints and uploads |
| `smoke_check.py` | the smoke run plus its checks; writes `smoke_result.json` (week 4 C0's run is committed) |
| `ckpt_train.py` | week 2 C1's checkpointed copy of the authors' `train_model` loop, v4: v2 plus an optional per-epoch `monitor` (v3) and a switch for the per-epoch attacked evaluation (v4) |

## Choices

| Choice | Value | Why |
| --- | --- | --- |
| TF32 on the A100 | off (`allow_tf32 = false`) | the ε = 0 models trained in full FP32 on a T4; TF32 would make the ε > 0 models' arithmetic differ. Turning it on is faster; a team decision |
| The authors' per-epoch PGD over all 10,000 test images | skipped (`per_epoch_adv_eval = false`) | part of their `train_model`; about a fifth of each epoch's time (an estimate from the image counts); it feeds only the per-epoch log and `best_model.pt`, and the project measures `model.pt`. It runs in eval mode and changes no weights directly, but it draws random numbers: PGD's random start from the GPU's generator, and one number from the CPU's default generator per pass over the test loader (which has no generator of its own), which shifts the next epoch's shuffle order. So a run without it is a different draw from the same procedure. The 1,000-image monitor stays, and C2 measures the final models on all 10,000 images |
| The 1,000-image monitor | in a forked random-number state | PGD's random start then leaves the training stream unchanged |
| Robustness evaluation after training | off | the A100 trains; every measurement runs on free tiers |
| Saved model | `model.pt`, the final epoch | as the authors' code saves it. No `best_model.pt` for ε > 0: it is chosen by the skipped evaluation |

## Before approval

1. **CIFAR-10 into the Hugging Face repository, once** (on Kaggle, with the dataset and `HF_TOKEN` attached):
   ```python
   from huggingface_hub import HfApi
   from kaggle_secrets import UserSecretsClient
   HfApi(token=UserSecretsClient().get_secret("HF_TOKEN")).upload_folder(
       folder_path="/kaggle/input/datasets/ashleshaanil/cifar-10/data/cifar-10-batches-py",
       path_in_repo="data/cifar-10-batches-py",
       repo_id="algoverse-iua/week2-c1-checkpoints", repo_type="model")
   ```
2. **Smoke test on a free GPU** (Kaggle T4, Internet on): clone this repository, set `HF_TOKEN` in the
   environment, and run `python scripts/set_b/week2_c5/smoke_check.py`. It runs the launcher with `--smoke`
   (three runs at once, 2 epochs each, classes 0 and 1, a checkpoint every epoch, under `smoke_test/a100/<time>/`)
   and checks that CIFAR-10 is in the Hugging Face repository, that each log has two epoch lines without the
   per-epoch attacked accuracy, and that each `run_info.json` records `per_epoch_adv_eval` as `a100.toml` sets it.
   It writes `smoke_result.json`; the one committed beside it is week 4 C0's run.

## At approval

```bash
git clone https://github.com/msyvr/iuha && cd iuha
uv sync
export HF_TOKEN=<token>                       # a write token for the team organization
RUN="uv run --with torch --with torchvision --with nnsight --with huggingface_hub python scripts/set_b/week2_c5/launch_a100.py"
$RUN --dry-run                                # the plan: 9 runs, 3 at a time
tmux new -s train                             # so the runs survive a dropped connection
$RUN                                          # detach with Ctrl-b d; reattach with tmux attach -t train
```

Follow a run: `tail -f ~/a100_work/logs/eps_0.01_run_0.log`. If anything stops, start the launcher again: finished
runs are skipped, the others resume from their newest checkpoint.

Each run also records `run_info.json` (ε, seed, GPU, PyTorch, TF32, `per_epoch_adv_eval`, the authors' and this
repository's commits) beside its checkpoints. Each checkpoint records `per_epoch_adv_eval` too, and a run refuses to
resume from a checkpoint made with the other setting.

## For the paper's methods

The ε > 0 models were trained with Bereska et al.'s `train_model` loop at commit `acd8e77`, except that the
accuracy under attack on the 10,000 test images after every epoch was omitted. It only selects their
`best_model.pt`; we analyse the final-epoch model, `model.pt`.