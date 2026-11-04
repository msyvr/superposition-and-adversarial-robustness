"""Task B3, the toy model's dry run: the standard and adversarial arms at S = 0.9 and at S = 0, restart 0.

Writes toy_dry_run_results.json beside this script, with four readouts for each of the four models: features per
dimension, interference, vulnerability, and wall time with the device it ran on. Restart 0 is outside the grid;
its numbers check the code and enter no result.

    uv run python scripts/toy/week1_b3/toy_dry_run.py

--steps and --out are for quick checks of the script; the committed results use the config's steps.
"""

import argparse
import dataclasses
import json
import platform
import sys
from pathlib import Path

import torch

from iuha.config import load
from iuha.toy.experiment import run
from iuha.toy.settings import ToySettings

DRY_RUN_RESTART = 0
RESULTS = Path(__file__).with_name("toy_dry_run_results.json")
READOUTS = {
    "fpd": "features per dimension, ||W||_F^2 / 20, the hidden width",
    "interference": "mean of (w_i . w_j)^2 over feature pairs i != j, w_i = w[:, i]",
    "vulnerability": "attacked over clean reconstruction error at this S, divided by the same ratio at S = 0 "
    "for the same arm (so 1 at S = 0)",
    "wall_seconds": "training plus measuring, on the device named in device",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Toy model dry run (task B3).")
    parser.add_argument("--device", default="cpu", help="torch device (default cpu, the fastest for this model)")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for torch (default 1, the fastest)")
    parser.add_argument("--steps", type=int, help="override the config's steps, for a quick check only")
    parser.add_argument("--out", type=Path, default=RESULTS, help="where to write the results")
    return parser.parse_args()


def report(row):
    print(
        f"{row['arm']:<11} S={row['sparsity']:<4} fpd={row['fpd']:.3f} interference={row['interference']:.5f} "
        f"attacked/clean={row['attacked_over_clean']:.3f} train={row['train_seconds']:.0f}s on {row['device']}",
        flush=True,
    )


def main():
    args = parse_args()
    settings = ToySettings.from_config(load()["toy"])
    if args.steps is not None:
        settings = dataclasses.replace(settings, steps=args.steps)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    rows = run((settings.dry_run_sparsity, 0.0), DRY_RUN_RESTART, settings, device, on_model=report)
    models = [{**row, "wall_seconds": row["train_seconds"] + row["measure_seconds"]} for row in rows]
    results = {
        "task": "B3 dry run. Restart 0 is outside the grid: these numbers check the code and enter no result.",
        "paper": "Gorton and Lewis (2025), arXiv:2508.17456, Section 3",
        "readouts": READOUTS,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
        },
        "settings": dataclasses.asdict(settings),
        "models": models,
    }
    args.out.write_text(json.dumps(results, indent=2) + "\n")

    print(f"\nvulnerability (relative to the same arm at S = 0), written to {args.out}")
    for row in models:
        print(f"  {row['arm']:<11} S={row['sparsity']:<4} {row['vulnerability']:.3f}  wall {row['wall_seconds']:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
