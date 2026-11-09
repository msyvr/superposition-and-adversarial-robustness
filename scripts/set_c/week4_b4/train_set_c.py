"""Train one set (c) model (week 4, B4): standard training on robust_CIFAR or non_robust_CIFAR, the set (b) settings.

Written by team iuha (Track B). Bereska et al.'s code at acd8e77 and the launch kit's ckpt_train.py (week 2 C5, v4),
both unchanged: ResNet-18, all ten classes, 200 epochs, batch 128, SGD at 0.1 with momentum 0.9 and weight decay 5e-4,
decay at epochs 100 and 150, ε = 0, training seed 42 + run, as set (b)'s ε = 0 models. The one difference is the
training set: ckpt_train's create_dataloaders_from_config is replaced by set_c_loaders (iuha.constructed), which
trains on the constructed set and validates on the real CIFAR-10 test set. So the history's val_acc is clean accuracy
on the real test set after each epoch, and robustness.json is accuracy on it at the authors' test epsilons.

A checkpoint every 10 epochs. With --hf-repo (and HF_TOKEN set), each is copied to <repo>/<prefix>/<set>/run_<run>/ and
a run resumes from the newest one there; without it, a run resumes from --work only.

  python scripts/set_c/week4_b4/train_set_c.py --set robust_CIFAR --run 0 --data-root <folder with both sets> \\
      --cifar-dir <folder holding cifar-10-batches-py> --work <folder> [--hf-repo <repo> --log <file>] [--smoke]

--smoke trains --smoke-epochs epochs (default one) under smoke/ (the dataset class's one-epoch test).
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1] / "set_b" / "week2_c5"  # ckpt_train.py; on Kaggle the kernel writes it beside this file
AUTHORS_REPO = "https://github.com/leonardbereska/superposition-measurement"
AUTHORS_COMMIT = "acd8e776a7a484488726378724f4b1b047837947"
SETS = ("robust_CIFAR", "non_robust_CIFAR")
RUNS = (0, 1, 2)
EPOCHS, BATCH, EVERY = 200, 128, 10
PREFIX = "set_c/cifar10_resnet18/batch128"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def authors_code(work: Path) -> Path:
    """Bereska et al.'s code at the pinned commit, cloned once into --work."""
    authors = work / "superposition-measurement"
    if not (authors / ".git").exists():
        subprocess.run(["git", "clone", "-q", AUTHORS_REPO, str(authors)], check=True)
    subprocess.run(["git", "-C", str(authors), "checkout", "-q", AUTHORS_COMMIT], check=True)
    return authors / "experiments" / "adversarial"


def import_code(work: Path):
    """ckpt_train and set_c_loaders, from the repository or from the files a Kaggle kernel writes beside this one."""
    sys.path.insert(0, str(authors_code(work)))
    sys.path.insert(0, str(KIT if (KIT / "ckpt_train.py").exists() else HERE))
    import ckpt_train
    try:
        from iuha.constructed import set_c_loaders
    except ImportError:
        sys.path.insert(0, str(HERE))
        from constructed import set_c_loaders
    return ckpt_train, set_c_loaders


def repo_commit() -> str | None:
    """The repository's commit: from git, or from IUHA_REPO_COMMIT, which the Kaggle kernel sets."""
    head = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return head.stdout.strip() if head.returncode == 0 else os.environ.get("IUHA_REPO_COMMIT")


def run_info(a, cfg, ckpt_train, device) -> dict:
    import torch
    files = {f: sha256(a.data_root / a.set / f) for f in ("CIFAR_ims", "CIFAR_lab")}
    gpu = torch.cuda.get_device_name(torch.cuda.current_device()) if device.type == "cuda" else None
    return {"set": a.set, "run": a.run, "training_seed": 42 + a.run, "epsilon": 0.0, "smoke": a.smoke,
            "classes": 10, "n_epochs": cfg["training"]["n_epochs"], "checkpoint_every": EVERY,
            "batch_size": cfg["training"]["batch_size"], "learning_rate": cfg["training"]["learning_rate"],
            "device": device.type, "gpu": gpu, "torch": torch.__version__,
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None,
            "authors_commit": AUTHORS_COMMIT, "ckpt_train": ckpt_train.VERSION, "repo_commit": repo_commit(),
            "training_files_sha256": files, "validation": "the real CIFAR-10 test set (10,000 images)"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", choices=SETS, required=True)
    ap.add_argument("--run", type=int, choices=RUNS, required=True)
    ap.add_argument("--data-root", type=Path, required=True, help="the folder holding robust_CIFAR/ and non_robust_CIFAR/")
    ap.add_argument("--cifar-dir", type=Path, required=True, help="the folder holding cifar-10-batches-py/")
    ap.add_argument("--work", type=Path, required=True, help="authors' code and the runs' local files")
    ap.add_argument("--hf-repo", help="copy checkpoints here and resume from it (needs HF_TOKEN)")
    ap.add_argument("--prefix", default=PREFIX)
    ap.add_argument("--log", type=Path, help="this run's log, copied to Hugging Face with each checkpoint")
    ap.add_argument("--smoke", action="store_true", help="a short test under smoke/")
    ap.add_argument("--smoke-epochs", type=int, default=1, help="epochs for --smoke")
    ap.add_argument("--smoke-lr", type=float, help="a learning rate for --smoke only (a diagnosis, not set (c)'s)")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)

    ckpt_train, set_c_loaders = import_code(a.work)
    import torch
    from config import get_default_config, update_config
    from main import create_dataloaders_from_config

    torch.backends.cuda.matmul.allow_tf32 = False  # full FP32, as set (b)
    torch.backends.cudnn.allow_tf32 = False
    cfg = get_default_config(testing_mode=False, dataset_type="cifar10", selected_classes=tuple(range(10)))
    cfg = update_config(cfg, {"training": {"batch_size": BATCH}})
    cfg["data_dir"] = str(a.cifar_dir)
    cfg["training"]["n_epochs"] = a.smoke_epochs if a.smoke else EPOCHS
    if a.smoke_lr is not None:
        if not a.smoke:
            sys.exit("--smoke-lr is for --smoke tests only")
        cfg["training"]["learning_rate"] = a.smoke_lr
    if not a.smoke and cfg["training"]["n_epochs"] != EPOCHS:
        sys.exit(f"the authors' config gives {cfg['training']['n_epochs']} epochs, not {EPOCHS}")
    device = cfg["device"]

    _, real_test = create_dataloaders_from_config(cfg)  # the authors' CIFAR-10 test set, as set (b) validates on
    test_set = real_test.dataset

    def set_c_dataloaders(config):
        """Replaces ckpt_train's create_dataloaders_from_config: the constructed set trains, the real test set
        validates."""
        loaders = set_c_loaders(a.data_root, a.set, test_set, config["training"]["batch_size"])
        print(f"training on {a.set} ({len(loaders[0].dataset)} images); validating on the real CIFAR-10 test set "
              f"({len(loaders[1].dataset)} images)", flush=True)
        return loaders

    ckpt_train.create_dataloaders_from_config = set_c_dataloaders

    prefix = f"{'smoke/' if a.smoke else ''}{a.prefix}/{a.set}/run_{a.run}"
    out_dir = a.work / "runs" / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") if a.hf_repo else None
    if a.hf_repo and not token:
        sys.exit("--hf-repo needs HF_TOKEN in the environment")
    upload_file = ckpt_train.hf_uploader(a.hf_repo, token, prefix) if a.hf_repo else None

    def upload(path):
        if upload_file:
            upload_file(path)
            if a.log and a.log.exists():
                upload_file(a.log)

    info = run_info(a, cfg, ckpt_train, device)
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    upload(out_dir / "run_info.json")
    print("run:", json.dumps(info), flush=True)

    resume, finished = ckpt_train.find_resume_checkpoint(out_dir, a.hf_repo, token, prefix)
    if finished:
        print(f"{a.set} run {a.run}: already complete in {a.hf_repo}/{prefix}", flush=True)
        return
    ckpt_train.train_with_checkpoints(cfg, epsilon=0.0, run_idx=a.run, out_dir=out_dir, every=EVERY,
                                      resume_from=resume, upload=upload if upload_file else None)
    upload(out_dir / "run_info.json")
    print(f"{a.set} run {a.run}: finished", flush=True)


if __name__ == "__main__":
    main()
