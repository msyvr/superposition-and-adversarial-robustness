"""Week 3, task B7: the penalty arm at every sparsity, restarts 1 to 10, at B6's tuned coefficients; then the
registered inclusion check.

Each model adds its sparsity's coefficient times ||W||_F^2 to the standard loss and is seeded by its restart, so the
three arms at one restart start from the same weights and see the same inputs. The coefficients are read from
config.toml's [toy_penalty_tuned], which must equal B6's tuning.json exactly. W and b go to checkpoints/toy/penalty/
(never committed); each file carries its coefficient. A model whose file exists is not retrained.

Then the inclusion rule (docs/prereg.md; week 2, B4): a sparsity is kept if the penalty arm's ten-restart mean FPD is
within 5 percent of the adversarial arm's; the excluded ones are dropped from every arm. FPD is the only readout
computed on a penalty-arm model here: the kept and excluded sparsities are posted, and inclusion.json committed,
before any other readout is computed on one (B8 checks). Writes, beside this script:
  inclusion.json  every penalty model's FPD and digest, each sparsity's means and gap, and the kept and excluded.

    uv run python scripts/toy/week3_b7/penalty_grid.py

--steps, --restarts and --grid-points are for quick checks of the script; they take the coefficients from --tuning
and need --checkpoints and --out apart from the real ones.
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
from iuha.toy.grid import arm_fpd, json_safe, train_missing
from iuha.toy.penalty import (
    PenaltySettings,
    inclusion,
    penalty_jobs,
    tuned_coefficients,
)
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import single_thread

CHECKPOINTS = ROOT / "checkpoints" / "toy"
TUNING = ROOT / "scripts" / "toy" / "week3_b6" / "tuning.json"
P4 = ROOT / "scripts" / "toy" / "week2_b2" / "p4.json"
RESULTS = Path(__file__).with_name("inclusion.json")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="The penalty arm on the full grid, and inclusion (week 3, B7).")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2), help="training processes")
    parser.add_argument("--steps", type=int, help="override the config's steps, for a quick check only")
    parser.add_argument("--restarts", type=int, help="override the config's restarts, for a quick check only")
    parser.add_argument("--grid-points", type=int, help="override the config's grid, for a quick check only")
    parser.add_argument("--checkpoints", type=Path, help=f"every arm's W and b (default {CHECKPOINTS})")
    parser.add_argument("--tuning", type=Path, default=TUNING, help="B6's results")
    parser.add_argument("--out", type=Path, help=f"the JSON results (default {RESULTS})")
    args = parser.parse_args(argv)
    args.quick = any(v is not None for v in (args.steps, args.restarts, args.grid_points))
    if args.quick and None in (args.checkpoints, args.out):
        parser.error("--steps, --restarts and --grid-points need --checkpoints and --out, apart from the real ones")
    return argparse.Namespace(**{**vars(args), "checkpoints": args.checkpoints or CHECKPOINTS,
                                 "out": args.out or RESULTS})


def check_targets(tuning, adversarial):
    """The adversarial models inclusion compares against are the ones B6 tuned to, file for file."""
    for record in tuning["by_sparsity"]:
        tuned = {int(r): v["weights_sha256"] for r, v in record["target"]["adversarial_by_restart"].items()}
        now = {r: v["weights_sha256"] for r, v in adversarial[record["sparsity_index"]]["restarts"].items()}
        if tuned != now:
            raise SystemExit(f"S index {record['sparsity_index']}: the adversarial models differ from B6's targets")


def main(argv=None):
    args = parse_args(argv)
    settings = ToySettings.from_config(load()["toy"])
    overrides = {k: v for k, v in (("steps", args.steps), ("restarts", args.restarts),
                                   ("grid_points", args.grid_points)) if v is not None}
    settings = dataclasses.replace(settings, **overrides)
    penalty = PenaltySettings.from_config(load()["toy_penalty"])
    tuning = json.loads(args.tuning.read_text())
    if args.quick:
        coefficients = dict(enumerate(tuning["coefficients"]))
    else:
        coefficients = tuned_coefficients(load()["toy_penalty_tuned"], settings.grid_points, tuning["coefficients"])
    single_thread()

    train_missing(penalty_jobs(settings), settings, args.checkpoints, args.workers, coefficients)
    penalized = arm_fpd("penalty", settings, args.checkpoints, coefficients)
    adversarial = arm_fpd("adversarial", settings, args.checkpoints)
    check_targets(tuning, adversarial)
    ks = sorted(penalized)
    result = inclusion([penalized[k]["sparsity"] for k in ks], [penalized[k]["mean_fpd"] for k in ks],
                       [adversarial[k]["mean_fpd"] for k in ks], penalty.inclusion_tolerance)
    converged = {r["sparsity_index"]: r["converged"] for r in tuning["by_sparsity"]}
    in_range = None if args.quick else json.loads(P4.read_text())["superposition_range"]["indices"]

    output = {
        "task": "Week 3 B7: the penalty arm on the full grid at B6's coefficients, and the registered inclusion check",
        "rule": "kept if the penalty arm's ten-restart mean FPD is within inclusion_tolerance of the adversarial "
        "arm's; the excluded sparsities are dropped from every arm (docs/prereg.md)",
        "recorded_on_penalty_models": "FPD only, until this file is committed and its sparsities posted",
        "code": code_version(("src", "config.toml", "scripts/toy")),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "platform": platform.platform(), "torch_threads_per_process": 1},
        "settings": dataclasses.asdict(settings),
        "penalty_settings": dataclasses.asdict(penalty),
        "kept": list(result.kept),
        "excluded": [dataclasses.asdict(e) for e in result.excluded],
        "superposition_range": in_range,
        "kept_in_superposition_range": None if in_range is None else [k for k in result.kept if k in in_range],
        "by_sparsity": [{
            "sparsity_index": k,
            "sparsity": penalized[k]["sparsity"],
            "coefficient": coefficients[k],
            "tuning_converged": converged[k],
            "penalty_mean_fpd": penalized[k]["mean_fpd"],
            "adversarial_mean_fpd": adversarial[k]["mean_fpd"],
            "gap": penalized[k]["mean_fpd"] / adversarial[k]["mean_fpd"] - 1,
            "kept": k in result.kept,
            "penalty_by_restart": {str(r): v for r, v in sorted(penalized[k]["restarts"].items())},
        } for k in ks],
    }
    args.out.write_text(json.dumps(json_safe(output), indent=2) + "\n")
    print(f"\nwritten to {args.out}")
    print(f"{'S':>7} {'coef':>10} {'pen FPD':>8} {'adv FPD':>8} {'gap':>7}  kept")
    for r in output["by_sparsity"]:
        print(f"{r['sparsity']:7.4f} {r['coefficient']:10.3g} {r['penalty_mean_fpd']:8.4f} "
              f"{r['adversarial_mean_fpd']:8.4f} {r['gap']:+7.2%}  {'yes' if r['kept'] else 'NO'}")
    print(f"\nkept: {len(result.kept)} of {len(ks)}; excluded: {[e.index for e in result.excluded]}")
    if in_range is not None:
        print(f"kept within the superposition range: {len(output['kept_in_superposition_range'])} of {len(in_range)}")
    print("Post the kept and excluded sparsities and commit inclusion.json before B8 reads the penalty arm.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
