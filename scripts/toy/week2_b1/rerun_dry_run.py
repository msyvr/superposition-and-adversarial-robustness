"""Week 2, task B1, first step: evidence that week 1's dry-run numbers came from the corrected toy code.

Retrains week 1's restart-0 standard-arm model at S = 0.9 on this commit, measures it as week 1 did, and compares
each readout with the value committed in scripts/toy/week1_b3/toy_dry_run_results.json. Identical values mean the
committed dry run ran on the code as corrected in week 1 (B2), so none of its numbers is discarded. Writes
rerun_dry_run.json beside this script.

    uv run python scripts/toy/week2_b1/rerun_dry_run.py
"""

import json
import math
import sys
from pathlib import Path

import torch

from iuha.config import ROOT, load
from iuha.toy.experiment import measure, train_model
from iuha.toy.settings import ToySettings

ARM = "standard"
RESTART = 0
WEEK1_RESULTS = ROOT / "scripts" / "toy" / "week1_b3" / "toy_dry_run_results.json"
OUT = Path(__file__).with_name("rerun_dry_run.json")
COMPARED = ("fpd", "interference", "clean_error", "attacked_error")


def week1_row(sparsity):
    rows = json.loads(WEEK1_RESULTS.read_text())["models"]
    matches = [r for r in rows if r["arm"] == ARM and r["restart"] == RESTART and math.isclose(r["sparsity"], sparsity)]
    if len(matches) != 1:
        raise ValueError(f"expected one {ARM} row at S = {sparsity} in {WEEK1_RESULTS}, found {len(matches)}")
    return matches[0]


def main():
    settings = ToySettings.from_config(load()["toy"])
    torch.set_num_threads(1)  # week 1's dry run used one thread; the order of float sums depends on it
    device = torch.device("cpu")
    sparsity = settings.dry_run_sparsity

    model, train_seconds = train_model(ARM, sparsity, RESTART, settings, device)
    now = measure(model, sparsity, RESTART, settings, device)
    before = week1_row(sparsity)
    comparison = {k: {"week1": before[k], "rerun": now[k], "identical": before[k] == now[k]} for k in COMPARED}
    result = {
        "task": "Week 2 B1: rerun of week 1's restart-0 standard model at S = 0.9 on the corrected code",
        "arm": ARM,
        "sparsity": sparsity,
        "restart": RESTART,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "train_seconds": train_seconds,
        "readouts": comparison,
        "all_identical": all(c["identical"] for c in comparison.values()),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    for name, c in comparison.items():
        print(f"{name:<15} week1={c['week1']!r:<24} rerun={c['rerun']!r:<24} identical={c['identical']}")
    print(f"all identical: {result['all_identical']}; written to {OUT}")


if __name__ == "__main__":
    sys.exit(main())
