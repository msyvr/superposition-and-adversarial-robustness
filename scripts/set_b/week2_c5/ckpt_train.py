"""Checkpointed training for Bereska et al.'s adversarial experiments.
 
A copy of the training loop in train_model (experiments/adversarial/training.py,
commit acd8e77) with one addition: a checkpoint every `every` epochs, so a run
can stop and resume across Kaggle sessions. Model, optimizer, scheduler, loss,
progressive epsilon, validation pass and best-epoch rule are the authors'.
Works for any epsilon, so the same file serves C5.
 
Each checkpoint holds: model, optimizer, scheduler, completed epoch, best-so-far
model with its epoch and score, training history, and the random-number state
(so the shuffling order after a resume continues as it would have).
 
Outputs per run, in the layout run_training_phase uses (eps_<e>/run_<i>/):
  model.pt        final-epoch model, same format as the authors' save_model
                  (this is what their code saves: early stopping is off for CIFAR-10)
  best_model.pt   model from the epoch with the best validation accuracy
                  (accuracy under attack when epsilon > 0), same format + epoch/score;
                  not written when epsilon > 0 and per_epoch_adv_eval is False
  robustness.json accuracy at the config's test epsilons, as run_training_phase writes
  history.json    per-epoch losses and accuracies
  ckpt_epochNNN.pt  checkpoints
"""
import json
import os
import re
import time
from pathlib import Path

import torch
from main import (
    create_attack_config,
    create_dataloaders_from_config,
    create_model_config,
    create_training_config,
)
from models import create_model
from torch import nn, optim
from training import (
    evaluate_model,
    evaluate_model_performance,
    get_progressive_epsilon,
    save_model,
    train_epoch,
)

VERSION = "2026-11-02 v4 (optional per-epoch attacked evaluation)"
CKPT_RE = re.compile(r"ckpt_epoch(\d{3})\.pt$")


def _cpu_bytes(state):
    """RNG states must be CPU uint8 tensors, wherever the checkpoint was loaded."""
    return torch.as_tensor(state).detach().to(device="cpu", dtype=torch.uint8)


# --------------------------------------------------------------------------
# Model, optimizer, scheduler and loss exactly as train_model builds them
# --------------------------------------------------------------------------
def _build(model_config, training_config, device):
    model = create_model(
        model_type=model_config.model_type,
        input_channels=model_config.input_channels,
        hidden_dim=model_config.hidden_dim,
        image_size=model_config.image_size,
        output_dim=model_config.output_dim,
        use_nnsight=False,
    ).to(device)

    if training_config.optimizer_type.lower() == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=training_config.learning_rate,
                              momentum=training_config.momentum,
                              weight_decay=training_config.weight_decay)
    else:
        optimizer = optim.Adam(model.parameters(), lr=training_config.learning_rate,
                               weight_decay=training_config.weight_decay)

    scheduler = None
    if training_config.lr_schedule == "multistep" and training_config.lr_milestones is not None:
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
                                                   milestones=training_config.lr_milestones,
                                                   gamma=training_config.lr_gamma)

    criterion = nn.BCEWithLogitsLoss() if model_config.output_dim == 1 else nn.CrossEntropyLoss()
    return model, optimizer, scheduler, criterion


def _snapshot(model):
    """A real copy of the weights (the authors' state_dict().copy() still points at the live weights)."""
    return {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}


def _set_cuda_rng(states):
    if states is None or not torch.cuda.is_available():
        return
    for i, s in enumerate(states[:torch.cuda.device_count()]):
        torch.cuda.set_rng_state(_cpu_bytes(s), i)


# --------------------------------------------------------------------------
# Hugging Face helpers
# --------------------------------------------------------------------------
def hf_uploader(repo_id, token, prefix, retries=3):
    """Returns a function that copies a local file to <repo_id>/<prefix>/<file name>."""
    from huggingface_hub import HfApi
    api = HfApi(token=token)

    def upload(local_path):
        local_path = Path(local_path)
        for attempt in range(1, retries + 1):
            try:
                api.upload_file(path_or_fileobj=str(local_path),
                                path_in_repo=f"{prefix}/{local_path.name}",
                                repo_id=repo_id, repo_type="model",
                                commit_message=f"{prefix}/{local_path.name}")
                print(f"\tuploaded {local_path.name} to {repo_id}/{prefix}")
                return True
            except Exception as e:  # noqa: BLE001 (an upload failure of any kind must not stop a training run)
                print(f"\tupload attempt {attempt} of {local_path.name} failed: {e}")
                time.sleep(30)
        print(f"\tWARNING: {local_path.name} not uploaded; it is still in {local_path.parent}")
        return False

    return upload


def find_resume_checkpoint(local_dir, repo_id=None, token=None, prefix=None):
    """Latest checkpoint for this run, from the local folder or the Hugging Face repo.

    Returns (path or None, finished: bool). finished=True means model.pt is
    already in the repo, so the run is complete.
    """
    local_dir = Path(local_dir)
    best_epoch, best_path = 0, None
    for p in local_dir.glob("ckpt_epoch*.pt"):
        m = CKPT_RE.search(p.name)
        if m and int(m.group(1)) > best_epoch:
            best_epoch, best_path = int(m.group(1)), p

    if repo_id:
        from huggingface_hub import HfApi, hf_hub_download
        files = HfApi(token=token).list_repo_files(repo_id, repo_type="model")
        if f"{prefix}/model.pt" in files:
            return None, True
        remote = [(int(CKPT_RE.search(f).group(1)), f) for f in files
                  if f.startswith(prefix + "/") and CKPT_RE.search(f)]
        if remote:
            ep, name = max(remote)
            if ep > best_epoch:
                print(f"Downloading {name} from {repo_id} ...")
                path = hf_hub_download(repo_id, name, repo_type="model", token=token,
                                       local_dir=str(local_dir / "_hf"))
                best_epoch, best_path = ep, Path(path)
    return best_path, False


# --------------------------------------------------------------------------
# Training with checkpoints
# --------------------------------------------------------------------------
def train_with_checkpoints(cfg, epsilon, run_idx, out_dir, every=10, alpha=0.5,
                           resume_from=None, upload=None, eval_robustness=True, stop_after=None,
                           monitor=None, per_epoch_adv_eval=True, control=None):
    """Train one model like run_training_phase does for (epsilon, run_idx).

    stop_after: stop once this many epochs are done and checkpointed (used to test resuming).
    monitor: optional function model -> {name: percent}, called after each epoch's validation;
             its values join the epoch's log line and the history (week 2 C5). It must not change
             the model or the training random-number stream.
    per_epoch_adv_eval: when False, skips the authors' accuracy under attack on the whole validation set
             after every epoch (epsilon > 0; week 4 C0). That evaluation only feeds the log and
             best_model.pt, so best_model.pt is then not written; model.pt (the final epoch) is unchanged
             in kind. Its PGD random start draws from the GPU's random-number stream, so a run with it
             skipped is a different draw from the same procedure, not a copy of a run with it on.
    """
    if control is not None:
        import kit_adapter
        from attacks import generate_adversarial_examples
        if epsilon != 0 or run_idx != control.seed-42 or alpha != 0.5 or per_epoch_adv_eval:
            raise ValueError("invalid non-adversarial run settings")
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
            raise ValueError("disable both TF32 flags")
        kit_adapter.validate_location(control, out_dir, resume_from, every, upload, monitor)
        cfg = kit_adapter.configure(cfg, control)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = cfg["device"]
    seed = 42 + run_idx                     # the authors' rule
    batch_size = cfg["training"]["batch_size"]

    model_config = create_model_config(cfg)
    training_config = create_training_config(cfg)
    attack_config = create_attack_config(cfg)
    n_epochs = training_config.n_epochs
    if training_config.use_early_stopping:
        raise ValueError("Early stopping is on; this copy of the loop assumes the CIFAR-10 default (off).")

    train_loader, val_loader = create_dataloaders_from_config(cfg)

    torch.manual_seed(seed)                 # set right before the model is created, as in main.py
    model, optimizer, scheduler, criterion = _build(model_config, training_config, device)

    start_epoch = 0
    best_val_acc, best_adv_acc, best_epoch, best_state = 0.0, 0.0, 0, None
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_adv_acc": [], "epoch_seconds": []}

    if resume_from is not None:
        # Load on the CPU: the RNG states must stay CPU tensors; load_state_dict
        # below moves the model and optimizer tensors to the GPU itself.
        ck = torch.load(resume_from, map_location="cpu", weights_only=False)
        if control is not None:
            control.resume(ck)
            if ck["epoch"] not in range(10,201,10) or Path(resume_from).name != f"ckpt_epoch{ck['epoch']:03d}.pt":
                raise ValueError("wrong checkpoint epoch")
            if any(g["weight_decay"] != control.identity()["weight_decay"] for g in ck["optimizer"]["param_groups"]):
                raise ValueError("wrong checkpoint weight decay")
        elif "arm" in ck:
            raise ValueError("control checkpoint in original kit")
        for key, want in (("seed", seed), ("epsilon", epsilon), ("batch_size", batch_size)):
            if ck[key] != want:
                raise ValueError(f"Checkpoint {resume_from} has {key}={ck[key]}, this run needs {want}")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"]
        best_val_acc, best_adv_acc = ck["best_val_acc"], ck["best_adv_acc"]
        best_epoch, best_state = ck["best_epoch"], ck["best_model"]
        if ck.get("per_epoch_adv_eval", True) != per_epoch_adv_eval:
            raise ValueError(f"Checkpoint {resume_from} was made with per_epoch_adv_eval="
                             f"{ck.get('per_epoch_adv_eval', True)}, this run has {per_epoch_adv_eval}")
        history = ck["history"]
        torch.set_rng_state(_cpu_bytes(ck["rng_cpu"]))
        _set_cuda_rng(ck["rng_cuda"])
        print(f"Resumed from {resume_from}: {start_epoch}/{n_epochs} epochs done, "
              f"best epoch so far {best_epoch + 1}")

    if control is not None:
        info = out_dir / "arm_info.json"
        envelope = {"arm": control.identity(), "seed": seed, "run_idx": run_idx,
                    "batch_size": batch_size, "epsilon": epsilon, "kit_sha256": "a6e72b1d4c6dad46cb8e283efbc706012c6f150644f78c2b96da15205b0340cb"}
        if info.exists():
            if json.loads(info.read_text()) != envelope or resume_from is None:
                raise ValueError("existing run identity mismatch or missing checkpoint")
        elif resume_from is not None:
            raise ValueError("missing run identity")
        else:
            with info.open("x") as f:
                json.dump(envelope, f, indent=2)
    adversarial = epsilon > 0 and attack_config is not None
    adv_eval = adversarial and per_epoch_adv_eval
    print(f"Training eps={epsilon}, run {run_idx} (seed {seed}), batch {batch_size}, "
          f"epochs {start_epoch + 1}-{n_epochs}, device {device}"
          + ("" if adv_eval or not adversarial else ", per-epoch attacked evaluation skipped"))

    for epoch in range(start_epoch, n_epochs):
        t0 = time.perf_counter()

        # --- the authors' epoch (train_model) ---
        train_epsilon = get_progressive_epsilon(epoch, epsilon, n_epochs)
        if control is None:
            train_stats = train_epoch(model, train_loader, optimizer, criterion,
                                      train_epsilon, attack_config, alpha)
        else:
            train_stats = kit_adapter.train_epoch_control(
                control, epoch, model, train_loader, optimizer, criterion,
                attack_config, train_epoch, generate_adversarial_examples)
            rms = train_stats["perturbation_rms"]
            history.setdefault("perturbation_rms", []).append(rms)
            print(f"epoch {epoch+1} {control.kind} realised RMS {rms:.8g}", flush=True)
        if scheduler is not None:
            scheduler.step()
        val_metrics = evaluate_model(model, val_loader, criterion)
        history["train_loss"].append(train_stats["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])

        val_adv_acc = None
        if adv_eval:
            val_adv_acc = evaluate_model_performance(model, val_loader, [epsilon],
                                                     device, attack_config)[str(epsilon)]
            history["val_adv_acc"].append(val_adv_acc)
            if val_adv_acc > best_adv_acc:
                best_adv_acc, best_epoch, best_state = val_adv_acc, epoch, _snapshot(model)
        elif not adversarial and val_metrics["accuracy"] > best_val_acc:
            best_val_acc, best_epoch, best_state = val_metrics["accuracy"], epoch, _snapshot(model)
        # ----------------------------------------

        extra = monitor(model) if monitor is not None else {}
        for key, value in extra.items():
            history.setdefault(key, []).append(value)

        secs = time.perf_counter() - t0
        history["epoch_seconds"].append(secs)
        msg = (f"Epoch {epoch + 1:03d}/{n_epochs} | train loss {train_stats['loss']:.4f} | "
               f"val loss {val_metrics['loss']:.4f} | val acc {val_metrics['accuracy']:6.2f}%")
        if scheduler is not None:
            msg += f" | lr {scheduler.get_last_lr()[0]:.0e}"
        if val_adv_acc is not None:
            msg += f" | val adv acc {val_adv_acc:6.2f}%"
        for key, value in extra.items():
            msg += f" | {key} {value:6.2f}%"
        print(msg + f" | {secs:.0f} s", flush=True)

        done = epoch + 1
        if done % every == 0 or done == n_epochs:
            ck = {
                "epoch": done,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "best_epoch": best_epoch,
                "best_val_acc": best_val_acc,
                "best_adv_acc": best_adv_acc,
                "best_model": best_state,
                "history": history,
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "seed": seed, "epsilon": epsilon, "run_idx": run_idx, "batch_size": batch_size,
                "per_epoch_adv_eval": per_epoch_adv_eval,
                "model_config": model_config._asdict(),
            }
            if control is not None:
                ck["arm"] = control.identity()
            path = out_dir / f"ckpt_epoch{done:03d}.pt"
            tmp = out_dir / f"ckpt_epoch{done:03d}.tmp"
            torch.save(ck, tmp)
            os.replace(tmp, path)            # never leaves a half-written checkpoint
            for old in out_dir.glob("ckpt_epoch*.pt"):   # keep only the newest locally
                if old != path:
                    old.unlink()
            print(f"\tsaved {path.name}")
            if upload is not None:
                upload(path)
            if stop_after is not None and done >= stop_after:
                print(f"Stopping after epoch {done} (stop_after), as a session ending would.")
                return None

    # --- final files, as run_training_phase writes them ---
    save_model(model, model_config, out_dir / "model.pt")
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    finals = [out_dir / "history.json"]
    best_written = adv_eval or not adversarial
    if best_written:
        score = best_adv_acc if epsilon > 0 else best_val_acc
        torch.save({"model_state_dict": best_state, "model_config": model_config._asdict(),
                    "epoch": best_epoch + 1, "score": score,
                    "score_name": "val_adv_acc" if epsilon > 0 else "val_acc"},
                   out_dir / "best_model.pt")
        finals.insert(0, out_dir / "best_model.pt")

    if eval_robustness:
        robustness = evaluate_model_performance(model=model, dataloader=val_loader,
                                                epsilons=cfg["adversarial"]["test_epsilons"],
                                                attack_config=attack_config, device=device)
        with open(out_dir / "robustness.json", "w") as f:
            json.dump(robustness, f, indent=4)
        print("Robustness:", robustness)
        finals.append(out_dir / "robustness.json")

    print(f"Finished. Final epoch {n_epochs}: val acc {history['val_acc'][-1]:.2f}%. "
          + (f"Best epoch {best_epoch + 1}: {score:.2f}%." if best_written
             else "No best_model.pt: the per-epoch attacked evaluation was skipped."))
    if upload is not None:
        for p in finals:
            upload(p)
        upload(out_dir / "model.pt")         # last, so model.pt in the repo means 'run complete'
    return model
