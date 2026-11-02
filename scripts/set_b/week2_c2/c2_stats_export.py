"""Week 2 C2: write the two CSV summaries from the committed activation_stats JSON files.

Reads  run_0/activation_stats.json, run_1/..., run_2/...  in the folder given (default: this script's folder)
and writes, in the same folder:
  activation_stats_summary.csv      one row per model x stage: mean, mean norm, per-channel std summary
  activation_stats_per_channel.csv  one row per model x stage x channel: channel mean and std

Usage:  uv run python scripts/set_b/week2_c2/c2_stats_export.py [folder]
No GPU, no network: it only reads the JSON files.
"""

import csv
import json
import statistics
import sys
from pathlib import Path

RUNS = (0, 1, 2)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(folder: Path) -> None:
    summary, per_channel = [], []
    for run in RUNS:
        rec = load_json(folder / f"run_{run}" / "activation_stats.json")
        for stage, d in rec["stages"].items():
            std = d["per_channel_std"]
            summary.append({
                "run": run,
                "training_seed": rec.get("train_seed", 42 + run),
                "stage": stage,
                "channels": d["channels"],
                "height": d["spatial"][0],
                "width": d["spatial"][1],
                "rows": d["rows"],
                "mean": d["mean"],
                "mean_norm": d["mean_norm"],
                "per_channel_std_mean": statistics.mean(std),
                "per_channel_std_min": min(std),
                "per_channel_std_max": max(std),
                "dead_channels_std0": sum(1 for s in std if s == 0),
                "accuracy_on_images": rec.get("accuracy_on_images"),
                "image_seed": rec["images"]["seed"],
                "image_fingerprint": rec["images"]["index_fingerprint"],
                "activations_py": rec["code"]["activations_py"],
                "repo_commit": rec["code"].get("repo_commit", ""),
            })
            for ch, (m, s) in enumerate(zip(d["per_channel_mean"], std, strict=True)):
                per_channel.append({"run": run, "stage": stage, "channel": ch, "mean": m, "std": s})

    for name, rows in (("activation_stats_summary.csv", summary),
                       ("activation_stats_per_channel.csv", per_channel)):
        path = folder / name
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
