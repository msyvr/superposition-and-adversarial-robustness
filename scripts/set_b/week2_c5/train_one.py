"""Train one set (b) model on the A100 (week 2, C5). Started by launch_a100.py, one process per run.

Uses ckpt_train.py (week 2 C1's checkpointed copy of the authors' train_model loop, here v3 with an optional
per-epoch monitor): a checkpoint every 10 epochs, each copied to the Hugging Face repository, resuming from the
newest one. Adds one log line per epoch with the training loss, clean accuracy, and PGD accuracy on 1,000 fixed
test images. Trains only: no measure is computed here (measurement runs on free tiers).

Usage (normally through launch_a100.py):
  python scripts/set_b/week2_c5/train_one.py --eps 0.01 --run 0 [--config a100.toml] [--smoke PREFIX]
"""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=HERE / "a100.toml")
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--log", type=Path, help="this run's log file, copied to Hugging Face with each checkpoint")
    ap.add_argument("--smoke", help="smoke test under this Hugging Face prefix: classes 0 and 1, 2 epochs")
    a = ap.parse_args()
    conf = tomllib.loads(a.config.read_text(encoding="utf-8"))
    work = Path(conf["storage"]["work_dir"]).expanduser()

    authors = work / "superposition-measurement"
    sys.path.insert(0, str(authors / "experiments" / "adversarial"))
    sys.path.insert(0, str(HERE))                       # ckpt_train.py (v3) from this folder

    import ckpt_train
    import torch
    from config import get_default_config, update_config
    from main import create_attack_config, create_dataloaders_from_config
    from torch.utils.data import DataLoader, TensorDataset
    from training import evaluate_model, evaluate_model_performance

    assert torch.cuda.is_available(), "no GPU"
    allow_tf32 = conf["training"]["allow_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    per_epoch_adv_eval = conf["training"]["per_epoch_adv_eval"]
    torch.backends.cudnn.allow_tf32 = allow_tf32
    token = os.environ["HF_TOKEN"]

    # --- the authors' configuration --------------------------------------------------------------------------
    classes = (0, 1) if a.smoke else tuple(range(10))
    cfg = get_default_config(testing_mode=False, dataset_type="cifar10", selected_classes=classes)
    cfg = update_config(cfg, {"training": {"batch_size": conf["training"]["batch_size"]}})
    cfg["data_dir"] = str(work / "data")
    cfg["training"]["n_epochs"] = 2 if a.smoke else conf["training"]["n_epochs"]
    every = 1 if a.smoke else conf["training"]["checkpoint_every"]
    attack_config = create_attack_config(cfg)
    device = cfg["device"]

    # --- the monitor: clean and PGD accuracy on 1,000 fixed test images ---------------------------------------
    _, test_loader = create_dataloaders_from_config(cfg)
    ds = test_loader.dataset
    g = torch.Generator().manual_seed(conf["monitor"]["image_order_seed"])
    idx = torch.randperm(len(ds.data), generator=g)[:conf["monitor"]["images"]]
    monitor_loader = DataLoader(TensorDataset(ds.data[idx], ds.targets[idx]), batch_size=500)
    gpu = torch.cuda.current_device()

    def monitor(model):
        # A forked random-number state: PGD's random start must not change the training stream.
        with torch.random.fork_rng(devices=[gpu]):
            clean = evaluate_model(model, monitor_loader)["accuracy"]
            pgd = evaluate_model_performance(model, monitor_loader, [a.eps], device, attack_config)[str(a.eps)]
        return {f"clean acc ({len(idx)})": clean, f"PGD acc ({len(idx)})": pgd}

    # --- where the run lives, locally and on Hugging Face ------------------------------------------------------
    base = a.smoke or conf["storage"]["prefix"]
    prefix = f"{base}/eps_{a.eps}/run_{a.run}"
    out_dir = work / "runs" / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_id = conf["storage"]["hf_repo"]
    upload_file = ckpt_train.hf_uploader(repo_id, token, prefix)

    def upload(path):
        upload_file(path)
        if a.log and a.log.exists():
            upload_file(a.log)

    head = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=False)
    info = {
        "epsilon": a.eps, "run": a.run, "training_seed": 42 + a.run, "smoke": bool(a.smoke),
        "classes": len(classes), "n_epochs": cfg["training"]["n_epochs"], "checkpoint_every": every,
        "batch_size": cfg["training"]["batch_size"], "allow_tf32": allow_tf32,
        "per_epoch_adv_eval": per_epoch_adv_eval,
        "monitor_images": len(idx), "monitor_image_order_seed": conf["monitor"]["image_order_seed"],
        "gpu": torch.cuda.get_device_name(gpu), "torch": torch.__version__,
        "authors_commit": conf["authors"]["commit"], "ckpt_train": ckpt_train.VERSION,
        "repo_commit": head.stdout.strip() if head.returncode == 0 else None,
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    upload_file(out_dir / "run_info.json")
    print("run:", json.dumps(info), flush=True)

    resume, finished = ckpt_train.find_resume_checkpoint(out_dir, repo_id, token, prefix)
    if finished:
        print(f"eps {a.eps}, run {a.run}: already complete in {repo_id}/{prefix}", flush=True)
        return
    ckpt_train.train_with_checkpoints(cfg, epsilon=a.eps, run_idx=a.run, out_dir=out_dir, every=every,
                                      resume_from=resume, upload=upload, eval_robustness=False,
                                      monitor=monitor,per_epoch_adv_eval=per_epoch_adv_eval)
    if a.log and a.log.exists():
        upload_file(a.log)
    print(f"eps {a.eps}, run {a.run}: finished", flush=True)


if __name__ == "__main__":
    main()
