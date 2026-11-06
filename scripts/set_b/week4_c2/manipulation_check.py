"""Week 4 C2: the manipulation check. PGD-20 accuracy at l-inf epsilon = 0.03 on the CIFAR-10 test set for every
set (b) model; it passes if the epsilon = 0.03 models' mean exceeds the epsilon = 0 models' by at least 20 points
(a convention; docs/prereg.md, "Manipulation check, week 4"). Run it before any measure is read on the adversarial
models: if it fails, the set is retrained first.

Uses Bereska et al.'s code at the pinned commit: their model loading, test loader and evaluate_model_performance,
with their PGD settings (step 2/255, random start) and 20 steps instead of their default 10. Each model's attack
starts from the same random seed. Writes manipulation_check.json and manipulation_check.md next to this script.

From the repository root, on a machine with a GPU, HF_TOKEN set:
  uv run --with torchvision --with nnsight --with huggingface_hub python scripts/set_b/week4_c2/manipulation_check.py
On Kaggle (GPU T4, Internet on, HF_TOKEN secret): clone this repository, then
  pip install -q nnsight && python scripts/set_b/week4_c2/manipulation_check.py
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF_REPO = "algoverse-iua/week2-c1-checkpoints"
CIFAR_HF_PATH = "data/cifar-10-batches-py"
AUTHORS_REPO = "https://github.com/leonardbereska/superposition-measurement"
AUTHORS_COMMIT = "acd8e776a7a484488726378724f4b1b047837947"
ATTACK_EPSILON = 0.03
PGD_STEPS = 20
PGD_ALPHA = 2 / 255           # the authors' CIFAR-10 step size
ATTACK_SEED = 0               # the same random start for every model
PASS_MARGIN = 20.0            # percentage points (a convention)
RUNS = (0, 1, 2)
EPSILONS = (0.0, 0.01, 0.02, 0.03)


def model_path(eps: float, run: int) -> str:
    if eps == 0.0:            # trained on Kaggle in week 2 C1
        return f"week2_c1/cifar10_resnet18/batch128/eps_0.0/run_{run}/model.pt"
    return f"set_b/cifar10_resnet18/batch128/eps_{eps}/run_{run}/model.pt"   # the A100 grid


def hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except ImportError:
            pass
    if not token:
        sys.exit("set HF_TOKEN in the environment (on Kaggle: attach the HF_TOKEN secret)")
    return token


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=Path.home() / "c2_work", help="authors' code and CIFAR-10")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    token = hf_token()

    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    if not torch.cuda.is_available():
        sys.exit("no GPU: PGD-20 on 12 models needs one (on Kaggle: Accelerator GPU T4)")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # every model must be there before anything is evaluated
    files = set(HfApi(token=token).list_repo_files(HF_REPO))
    missing = [model_path(e, r) for e in EPSILONS for r in RUNS if model_path(e, r) not in files]
    if missing:
        sys.exit("missing models: " + ", ".join(missing))

    a.work.mkdir(parents=True, exist_ok=True)
    authors = a.work / "superposition-measurement"
    if not (authors / ".git").exists():
        subprocess.run(["git", "clone", "-q", AUTHORS_REPO, str(authors)], check=True)
    subprocess.run(["git", "-C", str(authors), "checkout", "-q", AUTHORS_COMMIT], check=True)
    sys.path.insert(0, str(authors / "experiments" / "adversarial"))
    from attacks import AttackConfig
    from config import get_default_config
    from main import create_dataloaders_from_config
    from training import evaluate_model_performance, load_model

    data = a.work / "data"
    if not (data / "cifar-10-batches-py" / "test_batch").exists():
        snapshot_download(HF_REPO, repo_type="model", token=token, allow_patterns=f"{CIFAR_HF_PATH}/*",
                          local_dir=a.work / "hf_data")
        data.mkdir(parents=True, exist_ok=True)
        (a.work / "hf_data" / CIFAR_HF_PATH).rename(data / "cifar-10-batches-py")
    cfg = get_default_config(testing_mode=False, dataset_type="cifar10", selected_classes=tuple(range(10)))
    cfg["data_dir"] = str(data)
    _, test_loader = create_dataloaders_from_config(cfg)
    n_test = len(test_loader.dataset)
    attack = AttackConfig(attack_type="pgd", pgd_steps=PGD_STEPS, pgd_alpha=PGD_ALPHA,
                          pgd_random_start=cfg["adversarial"]["pgd_random_start"])
    print(f"{n_test} test images; PGD-{PGD_STEPS}, l-inf eps {ATTACK_EPSILON}, step {PGD_ALPHA:.5f}, "
          f"random start {attack.pgd_random_start}, seed {ATTACK_SEED}", flush=True)

    results = []
    t0 = time.perf_counter()
    for eps in EPSILONS:
        for run in RUNS:
            path = model_path(eps, run)
            model, _ = load_model(hf_hub_download(HF_REPO, path, repo_type="model", token=token), device=device)
            model.eval()
            torch.manual_seed(ATTACK_SEED)
            torch.cuda.manual_seed_all(ATTACK_SEED)
            acc = evaluate_model_performance(model, test_loader, [0.0, ATTACK_EPSILON], device, attack)
            clean, pgd = float(acc[str(0.0)]), float(acc[str(ATTACK_EPSILON)])
            results.append({"training_epsilon": eps, "run": run, "training_seed": 42 + run, "model": path,
                            "clean_accuracy": clean, "pgd20_accuracy": pgd})
            print(f"eps {eps} run {run}: clean {clean:.2f}%, PGD-20 {pgd:.2f}% "
                  f"| {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
            del model
            torch.cuda.empty_cache()

    def pgd_of(eps):
        return [r["pgd20_accuracy"] for r in results if r["training_epsilon"] == eps]

    mean0, mean3 = statistics.mean(pgd_of(0.0)), statistics.mean(pgd_of(0.03))
    gap = mean3 - mean0
    passed = gap >= PASS_MARGIN
    summary = {
        "check": "PGD-20 accuracy at l-inf epsilon = 0.03, CIFAR-10 test set",
        "passes_if": f"mean(epsilon = 0.03 models) - mean(epsilon = 0 models) >= {PASS_MARGIN:g} points",
        "mean_pgd20_eps0": mean0, "mean_pgd20_eps0.03": mean3, "difference_points": gap, "passed": passed,
        "attack": {"epsilon": ATTACK_EPSILON, "steps": PGD_STEPS, "alpha": PGD_ALPHA,
                   "random_start": attack.pgd_random_start, "seed": ATTACK_SEED, "norm": "l-inf"},
        "test_images": n_test, "allow_tf32": False, "authors_commit": AUTHORS_COMMIT,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "models": results,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "manipulation_check.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    lines = ["# Week 4 C2: manipulation check", "",
             (f"PGD-20 at l-inf epsilon = {ATTACK_EPSILON} (step 2/255, random start, seed {ATTACK_SEED}), "
              f"{n_test:,} CIFAR-10 test images, Bereska et al.'s code at `{AUTHORS_COMMIT[:7]}`."), "",
             "| training epsilon | run 0 | run 1 | run 2 | mean PGD-20 | mean clean |",
             "| --- | --- | --- | --- | --- | --- |"]
    for eps in EPSILONS:
        rows = [r for r in results if r["training_epsilon"] == eps]
        lines.append(f"| {eps:g} | " + " | ".join(f"{r['pgd20_accuracy']:.2f}" for r in rows)
                     + f" | {statistics.mean(r['pgd20_accuracy'] for r in rows):.2f} | "
                     f"{statistics.mean(r['clean_accuracy'] for r in rows):.2f} |")
    lines += ["", (f"Difference, epsilon = 0.03 over epsilon = 0: **{gap:+.2f} points** "
                   f"(needs at least {PASS_MARGIN:g}): **{'PASSED' if passed else 'FAILED'}**."),
              "" if passed else "\nAdversarial training did not take: the set is retrained before any measure is read."]
    (a.out / "manipulation_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote manipulation_check.json and manipulation_check.md in {a.out}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
