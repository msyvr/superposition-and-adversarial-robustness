"""Collect set (c)'s six training records from Hugging Face, check them, and summarize them (week 4, B4).

Reads each run's run_info.json, history.json and robustness.json at a pinned revision of the team repository, copies
them to runs/<set>/run_<r>/, and writes runs_summary.json and runs_summary.md. Each run is checked against the
registered settings, the training commit and the training files' SHA-256. The SHA-256 of each model.pt (the model
after epoch 200, the one set (c) is measured on) is read from the repository's LFS record, not downloaded.

  HF_TOKEN=... uv run --with huggingface_hub python scripts/set_c/week4_b4/collect_runs.py
"""

import argparse
import json
import os
import shutil
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF_REPO = "algoverse-iua/week2-c1-checkpoints"
PREFIX = "set_c/cifar10_resnet18/batch128"
REVISION = "e8b7fc61336baee2c881379dec6160b6feea40bb"  # the last set (c) upload, November 10, 2026, 03:12 EST
SETS = ("robust_CIFAR", "non_robust_CIFAR")
RUNS = (0, 1, 2)
RECORDS = ("run_info.json", "history.json", "robustness.json")
CHECK_EPOCH = 30
CHANCE_PCT = 10.0

TRAIN_COMMIT = "29dfad60efd179db116ee524ce2faf9fef4cca90"
AUTHORS_COMMIT = "acd8e776a7a484488726378724f4b1b047837947"
TRAINING_SHA256 = {  # from this directory's README
    "robust_CIFAR": {"CIFAR_ims": "64d20d8bdfca55e074d0f592d900f42527a0ebbde91d730caad6c1aab298d9e5",
                     "CIFAR_lab": "5864e24be49310afda9345efc658dfcf6ba7ccd88afb77f5711dfc3fc2088d85"},
    "non_robust_CIFAR": {"CIFAR_ims": "746f7c4b18d3567d40e6b2005a8d04724bce4e583239e926937a41fc2be67b20",
                         "CIFAR_lab": "96c42989e52b533dc49ebaadfeb02f9e5df30e8582f355f4488ead59de7232e5"},
}
REGISTERED = {"epsilon": 0.0, "smoke": False, "classes": 10, "n_epochs": 200, "batch_size": 128,
              "learning_rate": 0.1, "allow_tf32": False, "repo_commit": TRAIN_COMMIT,
              "authors_commit": AUTHORS_COMMIT}


def download(revision: str) -> Path:
    """The six runs' small records at the pinned revision, in the Hugging Face cache."""
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set; the repository is private")
    patterns = [f"{PREFIX}/*/run_*/{name}" for name in RECORDS]
    return Path(snapshot_download(HF_REPO, repo_type="model", revision=revision, token=token,
                                  allow_patterns=patterns))


def model_sha256(revision: str) -> dict[str, str]:
    """Each run's model.pt SHA-256, from the LFS record (no download)."""
    from huggingface_hub import HfApi

    paths = [f"{PREFIX}/{s}/run_{r}/model.pt" for s in SETS for r in RUNS]
    infos = HfApi(token=os.environ["HF_TOKEN"]).get_paths_info(HF_REPO, paths, revision=revision, expand=True)
    return {info.path: info.lfs.sha256 for info in infos if info.lfs}


def check_run(set_name: str, run: int, info: dict, history: dict, robustness: dict) -> list[str]:
    """Every way this run differs from the registered settings and records; empty when it matches."""
    expected = {**REGISTERED, "set": set_name, "run": run, "training_seed": 42 + run,
                "training_files_sha256": TRAINING_SHA256[set_name]}
    problems = [f"{key}: {info.get(key)!r}, expected {value!r}" for key, value in expected.items()
                if info.get(key) != value]
    n = len(history["val_acc"])
    if n != REGISTERED["n_epochs"]:
        problems.append(f"history has {n} epochs")
    if abs(robustness["0.0"] - history["val_acc"][-1]) > 1e-6:
        problems.append(f"robustness.json at 0 ({robustness['0.0']}) differs from the final val_acc")
    return problems


def summarize_run(set_name: str, run: int, history: dict, robustness: dict, sha: str | None) -> dict:
    acc = history["val_acc"]
    best = max(range(len(acc)), key=lambda i: acc[i])
    return {"set": set_name, "run": run, "seed": 42 + run, "epoch30_acc": acc[CHECK_EPOCH - 1],
            "final_acc": acc[-1], "best_epoch": best + 1, "best_acc": acc[best],
            "attacked_acc": {eps: v for eps, v in robustness.items() if eps != "0.0"},
            "train_hours": round(sum(history["epoch_seconds"]) / 3600, 2), "model_sha256": sha}


def by_set(rows: list[dict]) -> dict:
    """Mean and sample standard deviation of the final accuracy across the three seeds, per set."""
    out = {}
    for s in SETS:
        finals = [row["final_acc"] for row in rows if row["set"] == s]
        out[s] = {"final_acc_mean": round(statistics.mean(finals), 3),
                  "final_acc_sd": round(statistics.stdev(finals), 3), "n": len(finals)}
    return out


def markdown(result: dict) -> str:
    eps = sorted(result["runs"][0]["attacked_acc"])
    source = (f"From `{HF_REPO}` at revision `{result['revision'][:10]}`. Accuracy is on the real CIFAR-10 test set "
              f"(10,000 images); chance is {CHANCE_PCT:.0f}%. The model measured is `model.pt`, after epoch 200.")
    lines = ["# Set (c)'s six models: training records (week 4, B4)", "", source, "",
             "| Set | Run (seed) | Epoch 30 | Final, epoch 200 | Best epoch | "
             + " | ".join(f"Authors' attack, ε = {e}" for e in eps) + " | Hours | model.pt SHA-256 |",
             "| --- | --- | --- | --- | --- | " + " | ".join("---" for _ in eps) + " | --- | --- |"]
    for row in result["runs"]:
        attacked = " | ".join(f"{row['attacked_acc'][e]:.2f}%" for e in eps)
        lines.append(f"| {row['set']} | {row['run']} ({row['seed']}) | {row['epoch30_acc']:.2f}% | "
                     f"{row['final_acc']:.2f}% | {row['best_epoch']} ({row['best_acc']:.2f}%) | {attacked} | "
                     f"{row['train_hours']} | `{(row['model_sha256'] or 'missing')[:12]}` |")
    lines += ["", "| Set | Final accuracy, mean ± SD across 3 seeds |", "| --- | --- |"]
    lines += [f"| {s} | {v['final_acc_mean']:.2f}% ± {v['final_acc_sd']:.2f} |" for s, v in result["by_set"].items()]
    status = "every run matches" if not result["problems"] else f"{len(result['problems'])} problems"
    checks = (f"Checks against the registered settings, commit `{TRAIN_COMMIT[:7]}` and the training files' "
              f"SHA-256: {status}.")
    lines += ["", checks]
    lines += [f"- {p}" for p in result["problems"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    root, shas = download(args.revision), model_sha256(args.revision)
    rows, problems = [], []
    for s in SETS:
        for r in RUNS:
            src, dst = root / PREFIX / s / f"run_{r}", HERE / "runs" / s / f"run_{r}"
            dst.mkdir(parents=True, exist_ok=True)
            records = {name: json.loads((src / name).read_text()) for name in RECORDS}
            for name in RECORDS:
                shutil.copyfile(src / name, dst / name)
            sha = shas.get(f"{PREFIX}/{s}/run_{r}/model.pt")
            problems += [f"{s} run {r}: {p}" for p in check_run(s, r, records["run_info.json"],
                                                                records["history.json"], records["robustness.json"])]
            problems += [] if sha else [f"{s} run {r}: no model.pt"]
            rows.append(summarize_run(s, r, records["history.json"], records["robustness.json"], sha))
    result = {"revision": args.revision, "runs": rows, "by_set": by_set(rows), "problems": problems}
    (HERE / "runs_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (HERE / "runs_summary.md").write_text(markdown(result))
    print(markdown(result))


if __name__ == "__main__":
    main()
