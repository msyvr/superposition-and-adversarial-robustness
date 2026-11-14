"""Week 5 B4: set (c)'s robustness readouts. PGD-20 accuracy and accuracy under Gaussian noise, six models.

Written by team iuha (Track B). Both readouts are set (b)'s, run on set (c)'s six models (week 4 B4, #62):
  * PGD-20 at l-inf epsilon = 0.03 on the CIFAR-10 test set, as week 4 C2's manipulation check
    (scripts/set_b/week4_c2/manipulation_check.py): Bereska et al.'s loader, model loading and
    evaluate_model_performance at acd8e77, their PGD (step 2/255, random start) with 20 steps, each model's attack
    from seed 0;
  * accuracy under Gaussian noise of l2 norm sigma x the mean input norm, sigma in {0.05, 0.1, 0.2, 0.4}, as week 5
    C1 (scripts/set_b/week5_c1/noise_robustness.py, whose noise and norm functions are imported): one draw per image
    from seed 0, scaled to each sigma, not clipped, on C1's 10,000 test images.

One file per model goes to Hugging Face under set_c/week5_b3/readouts/; a rerun skips finished models.

On a GPU, HF_TOKEN set:
  python scripts/set_c/week5_b3/set_c_readouts.py
  python scripts/set_c/week5_b3/set_c_readouts.py --report      # no GPU: set_c_readouts.json, .csv and .md
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "set_b" / "week5_c1"))
import noise_robustness  # week 5 C1's noise, so set (c)'s is set (b)'s
import set_c_measure as scm

c1 = scm.c1
ATTACK_EPSILON = 0.03
PGD_STEPS = 20
PGD_ALPHA = 2 / 255            # the authors' CIFAR-10 step size, as week 4 C2
ATTACK_SEED = 0                # the same random start for every model, as week 4 C2
SIGMAS = noise_robustness.SIGMAS
NOISE_SEED = noise_robustness.NOISE_SEED
COLUMNS = ("clean", "pgd20", *(f"sigma_{s:g}" for s in SIGMAS))


def readout_path(group: str, run: int) -> str:
    return f"{scm.HF_PREFIX}/readouts/{group}/run_{run}.json"


def summarize(rows: list[dict]) -> dict:
    """{group: {column: {"mean", "sd"}}} across each set's three seeds."""
    return {group: {col: {"mean": statistics.mean(r[col] for r in rows if r["group"] == group),
                          "sd": statistics.stdev(r[col] for r in rows if r["group"] == group)}
                    for col in COLUMNS} for group in scm.GROUPS}


def write_report(hub, out: Path) -> None:
    missing = [f"{g} run {r}" for g in scm.GROUPS for r in scm.RUNS if readout_path(g, r) not in hub.files]
    if missing:
        raise ValueError("no readouts yet for: " + ", ".join(missing))
    rows = [hub.read_json(readout_path(g, r)) for g in scm.GROUPS for r in scm.RUNS]
    summary = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "set_c_readouts.json").write_text(json.dumps({
        "pgd20": {"epsilon": ATTACK_EPSILON, "steps": PGD_STEPS, "alpha": PGD_ALPHA, "seed": ATTACK_SEED,
                  "norm": "l-inf", "as": "week 4 C2 (scripts/set_b/week4_c2/manipulation_check.py)"},
        "noise": {"sigmas": list(SIGMAS), "seed": NOISE_SEED, "mean_input_norm": rows[0]["mean_input_norm"],
                  "as": "week 5 C1 (scripts/set_b/week5_c1/noise_robustness.py)"},
        "summary": summary, "models": rows}, indent=1) + "\n", encoding="utf-8")
    with (out / "set_c_readouts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    head = "clean | PGD-20 | " + " | ".join(f"sigma {s:g}" for s in SIGMAS)
    lines = ["# Week 5 B4: set (c)'s robustness readouts", "",
             (f"Top-1 accuracy (%). PGD-20 at l-inf {ATTACK_EPSILON} (step 2/255, random start, seed {ATTACK_SEED}) on "
             f"the CIFAR-10 test set; Gaussian noise of l2 norm sigma x the mean input norm "
             f"({rows[0]['mean_input_norm']:.4f}), one draw per image (seed {NOISE_SEED}), not clipped. "
             f"{rows[0]['gpu']}, torch {rows[0]['torch']}, TF32 off."), "",
             f"| group | run | {head} |", "| --- " * (2 + len(COLUMNS)) + "|"]
    lines += [f"| {r['group']} | {r['run']} | " + " | ".join(f"{r[c]:.2f}" for c in COLUMNS) + " |" for r in rows]
    lines += ["", "Mean across the three seeds (standard deviation in brackets):", "",
              f"| group | {head} |", "| --- " * (1 + len(COLUMNS)) + "|"]
    lines += [f"| {g} | " + " | ".join(f"{s[c]['mean']:.2f} ({s[c]['sd']:.2f})" for c in COLUMNS) + " |"
              for g, s in summary.items()]
    (out / "set_c_readouts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def c2_evaluation(work: Path, device):
    """Week 4 C2's test loader, attack and evaluation, from Bereska et al.'s code (already on sys.path via SetB)."""
    from attacks import AttackConfig
    from config import get_default_config
    from main import create_dataloaders_from_config
    from training import evaluate_model_performance, load_model
    cfg = get_default_config(testing_mode=False, dataset_type="cifar10", selected_classes=tuple(range(10)))
    cfg["data_dir"] = str(work / "data")
    _, test_loader = create_dataloaders_from_config(cfg)
    attack = AttackConfig(attack_type="pgd", pgd_steps=PGD_STEPS, pgd_alpha=PGD_ALPHA,
                          pgd_random_start=cfg["adversarial"]["pgd_random_start"])

    def pgd20(model_file: str) -> tuple[float, float]:
        import torch
        model, _ = load_model(model_file, device=device)
        model.eval()
        torch.manual_seed(ATTACK_SEED)
        torch.cuda.manual_seed_all(ATTACK_SEED)
        acc = evaluate_model_performance(model, test_loader, [0.0, ATTACK_EPSILON], device, attack)
        return float(acc[str(0.0)]), float(acc[str(ATTACK_EPSILON)])

    return pgd20, attack.pgd_random_start, len(test_loader.dataset)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", help="collect the six models' readouts into --out (no GPU)")
    ap.add_argument("--work", type=Path, default=Path.home() / "set_c_work")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    hub = scm.Hub(c1.hf_token(), a.work)
    if a.report:
        write_report(hub, a.out)
        return

    import torch
    from huggingface_hub import hf_hub_download
    if not torch.cuda.is_available():
        sys.exit("no GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    setb = c1.SetB(hub, a.work)
    pgd20, random_start, n_test = c2_evaluation(a.work, setb.device)
    norm = noise_robustness.mean_input_norm(setb.images)
    noisy = {s: setb.images + noise_robustness.noise(setb.images, s * norm, NOISE_SEED) for s in SIGMAS}
    expected = scm.expected_sha256()
    print(f"{n_test} test images; PGD-{PGD_STEPS} at {ATTACK_EPSILON}; mean input norm {norm:.4f}", flush=True)
    for group, models in scm.GROUPS.items():
        for _, run, path in models:
            if readout_path(group, run) in hub.files:
                print(f"{group} run {run}: done", flush=True)
                continue
            model_file = hf_hub_download(c1.HF_REPO, path, repo_type="model", token=hub.token)
            sha = scm.file_sha256(model_file)
            if sha != expected[path]:
                sys.exit(f"{path}: SHA-256 {sha} is not week 4 B4's {expected[path]}")
            pgd_clean, pgd = pgd20(model_file)
            model = setb.load(path)
            row = {"group": group, "set": scm.SETS[group], "run": run, "training_seed": 42 + run, "model": path,
                   "model_sha256": sha, "clean": setb.accuracy(model, setb.images), "pgd20": pgd,
                   "pgd20_clean": pgd_clean, **{f"sigma_{s:g}": setb.accuracy(model, noisy[s]) for s in SIGMAS},
                   "mean_input_norm": norm, "pgd_random_start": random_start, "test_images": n_test,
                   "images_fingerprint": setb.fingerprint, "authors_commit": c1.AUTHORS_COMMIT, **c1.platform()}
            hub.write_json(row, readout_path(group, run))
            print(f"{group} run {run}: " + " | ".join(f"{c} {row[c]:.2f}" for c in COLUMNS), flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
