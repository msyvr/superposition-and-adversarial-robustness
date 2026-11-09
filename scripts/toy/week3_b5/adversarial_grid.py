"""Week 3, task B5: the adversarial arm at every sparsity of the grid, restarts 1 to 10.

Each model is trained with the attack and the mixture in config.toml's [toy] (Gorton and Lewis Section 3.1.4: the
one-step L2 attack at 0.1 of each input's own norm, the loss half clean and half attacked), seeded by its restart as
the standard arm was, so both arms at one restart start from the same weights and see the same inputs. W and b go to
checkpoints/toy/adversarial/ (never committed; uploaded with the standard arm's). A model whose file exists is not
retrained, so an interrupted run resumes. Then every saved model is read, and written beside this script:
  adversarial_grid.json  week 2's readouts (B1) of every model, the settings, and the means over restarts.

Vulnerability and the count are read on every arm together, in week 3's B8.

    uv run python scripts/toy/week3_b5/adversarial_grid.py

--steps and --restarts are for quick checks of the script, and need --checkpoints and --out apart from the real
ones; the committed results use the config's values.
"""

import argparse
import dataclasses
import json
import os
import platform
import sys
from pathlib import Path

import torch

from iuha.config import ROOT, load
from iuha.provenance import code_version
from iuha.toy.grid import by_sparsity, json_safe, read_rows, train_missing
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import grid_jobs, single_thread

ARM = "adversarial"
RESULTS = Path(__file__).with_name("adversarial_grid.json")
CHECKPOINTS = ROOT / "checkpoints" / "toy"
SUMMARIZED = (
    "stored_count",
    "fpd",
    "interference",
    "fixed_energy_interference",
    "worst_case_cosine_stored_mean",
    "code_mean_norm",
)


def parse_args(argv=None):
    """A quick check (--steps or --restarts) must name its own --checkpoints and --out, so it can neither fill the
    real grid's files with short-trained models nor overwrite the committed results."""
    parser = argparse.ArgumentParser(description="The adversarial arm on the full grid (week 3, task B5).")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2), help="training processes")
    parser.add_argument("--steps", type=int, help="override the config's steps, for a quick check only")
    parser.add_argument("--restarts", type=int, help="override the config's restarts, for a quick check only")
    parser.add_argument("--checkpoints", type=Path, help=f"where W and b go (default {CHECKPOINTS})")
    parser.add_argument("--out", type=Path, help=f"the JSON results (default {RESULTS})")
    args = parser.parse_args(argv)
    quick = args.steps is not None or args.restarts is not None
    if quick and (args.checkpoints is None or args.out is None):
        parser.error("--steps and --restarts need --checkpoints and --out, apart from the real grid's")
    return argparse.Namespace(
        **{**vars(args), "checkpoints": args.checkpoints or CHECKPOINTS, "out": args.out or RESULTS}
    )


def main(argv=None):
    args = parse_args(argv)
    settings = ToySettings.from_config(load()["toy"])
    overrides = {k: v for k, v in (("steps", args.steps), ("restarts", args.restarts)) if v is not None}
    settings = dataclasses.replace(settings, **overrides)
    single_thread()
    jobs = grid_jobs(ARM, settings)

    train_missing(jobs, settings, args.checkpoints, args.workers)
    print("reading every saved model", flush=True)
    rows = read_rows(jobs, settings, args.checkpoints)
    results = {
        "task": f"Week 3 B5: the adversarial arm on the full grid, restarts 1 to {settings.restarts}.",
        "paper": "Gorton and Lewis (2025), arXiv:2508.17456, Section 3.1.4; readouts from the proposal's Toy sweep",
        "readouts": "as week 2's B1: scripts/toy/week2_b1/standard_grid.json, field readouts",
        "seeds": "each model's training seed is its restart; its measuring seed is measure_seed_offset + restart",
        "checkpoints": f"W and b per model, checkpoints/toy/{ARM}/s{{sparsity_index}}_r{{restart}}.npz; "
        "weights_sha256 is each file's digest",
        "code": code_version(("src", "config.toml", "scripts/toy")),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "torch_threads_per_process": torch.get_num_threads(),
        },
        "settings": dataclasses.asdict(settings),
        "by_sparsity": by_sparsity(rows, SUMMARIZED),
        "models": rows,
    }
    args.out.write_text(json.dumps(json_safe(results), indent=2) + "\n")
    print(f"\nwritten to {args.out}")
    print(f"{'S':>7} {'stored':>7} {'FPD':>7} {'sq-dot':>9} {'fixed-E':>8}")
    for s in results["by_sparsity"]:
        print(f"{s['sparsity']:7.4f} {s['stored_count_mean']:7.1f} {s['fpd_mean']:7.3f} "
              f"{s['interference_mean']:9.5f} {s['fixed_energy_interference_mean']:8.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
