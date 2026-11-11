"""Week 5 C0: the T4 epsilon = 0 models' results table, all five runs (week 2 C1's runs 0-2, week 5 C0's runs 3-4).

Copies each run's history.json and robustness.json from algoverse-iua/week2-c1-checkpoints
(week2_c1/cifar10_resnet18/batch128/eps_0.0/run_N/) into run_N/ next to this script, and writes
week2_c1_results.csv and week2_c1_results.md here: the same table as the notebook's cell 3, for runs 0-4, plus each
run's mean seconds per epoch (a record of the GPU it trained on: about 43 s on a Kaggle T4).

From the repository root, HF_TOKEN set (no GPU):
  uv run --with huggingface_hub python scripts/set_b/week2_c1/results_table.py
"""

import csv
import json
import os
import shutil
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "algoverse-iua/week2-c1-checkpoints"
BASE = "week2_c1/cifar10_resnet18/batch128/eps_0.0"
RUNS = range(5)
FIELDS = ["run", "seed", "status", "final_val_acc", "best_val_acc", "best_epoch",
          "acc_eps_0.01", "acc_eps_0.02", "acc_eps_0.03", "seconds_per_epoch"]


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("set HF_TOKEN")
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    rows = []
    for run in RUNS:
        local = HERE / f"run_{run}"
        try:
            got = {name: hf_hub_download(REPO, f"{BASE}/run_{run}/{name}", repo_type="model", token=token)
                   for name in ("history.json", "robustness.json")}
        except HfHubHTTPError:
            rows.append({"run": run, "seed": 42 + run, "status": "not finished"})
            continue
        local.mkdir(exist_ok=True)
        for name, path in got.items():
            shutil.copyfile(path, local / name)
        hist = json.loads((local / "history.json").read_text(encoding="utf-8"))
        rob = json.loads((local / "robustness.json").read_text(encoding="utf-8"))
        acc = hist["val_acc"]
        best = max(acc)
        secs = hist.get("epoch_seconds")
        rows.append({
            "run": run, "seed": 42 + run, "status": "done",
            "final_val_acc": round(acc[-1], 2),
            "best_val_acc": round(best, 2),
            "best_epoch": acc.index(best) + 1,       # first epoch reaching the best, as the code picks
            "acc_eps_0.01": round(rob["0.01"], 2),
            "acc_eps_0.02": round(rob["0.02"], 2),
            "acc_eps_0.03": round(rob["0.03"], 2),
            "seconds_per_epoch": round(statistics.mean(secs), 1) if secs else "",
        })
        if not secs:
            print(f"note: run {run}'s history.json has no per-epoch seconds; keys: {sorted(hist)}", flush=True)

    lines = [
        "# week2_C1 and week5_C0: five ε = 0 models (CIFAR-10, ResNet-18, batch 128, 200 epochs)",
        "",
        "| Run | Seed | Final val acc (epoch 200) | Best val acc (epoch) | Acc at ε 0.01 / 0.02 / 0.03 | s / epoch |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        if r["status"] != "done":
            lines.append(f"| {r['run']} | {r['seed']} | not finished yet | | | |")
        else:
            lines.append(f"| {r['run']} | {r['seed']} | {r['final_val_acc']:.2f}% | "
                         f"{r['best_val_acc']:.2f}% (epoch {r['best_epoch']}) | "
                         f"{r['acc_eps_0.01']:.2f}% / {r['acc_eps_0.02']:.2f}% / {r['acc_eps_0.03']:.2f}% | "
                         f"{r['seconds_per_epoch']} |")
    lines += ["", f"Files: `{REPO}/{BASE}/run_N/`"]
    (HERE / "week2_c1_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (HERE / "week2_c1_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
