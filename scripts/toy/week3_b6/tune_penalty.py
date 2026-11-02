"""Week 3, task B6: the penalty arm's coefficient at every sparsity, tuned to the adversarial arm by the registered rule.

The rule (docs/prereg.md, "The weight-penalty arm's tuning and inclusion rule"; week 2, B4): at each sparsity,
bisection on the log of the coefficient over [1e-5, 1e-1], at most 20 steps, until the mean FPD of the penalty-arm
models at tuning seeds 101 to 103 is within 2 percent of the adversarial arm's ten-restart mean FPD there. The targets
are read from B5's saved models. Every sparsity tunes at once (iuha.toy.penalty.tune_all, which replays tune() on the
steps finished so far), so the tuning models of all of them share the processes. Each tuning model's FPD is saved
under states/toy/b6_tuning/ (never committed) as it finishes, so an interrupted run resumes; on tuning models FPD is
the only readout. Writes, beside this script:
  tuning.json  each sparsity's target, every step with each seed's FPD, and the tuned coefficient.
The coefficients then go into config.toml's [toy_penalty_tuned] by pull request, for B7.

    uv run python scripts/toy/week3_b6/tune_penalty.py

--steps, --restarts and --grid-points are for quick checks of the script, and need --checkpoints, --states and --out
apart from the real ones.
"""

import argparse
import dataclasses
import json
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import torch

from iuha.config import ROOT, load
from iuha.provenance import code_version
from iuha.toy.grid import file_sha256, json_safe
from iuha.toy.penalty import PenaltySettings, tune_all, tuning_fpd
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import (
    grid_jobs,
    load_model,
    missing_jobs,
    single_thread,
    weights_path,
)
from iuha.toy.utils import superposition

CHECKPOINTS = ROOT / "checkpoints" / "toy"
STATES = ROOT / "states" / "toy" / "b6_tuning"
RESULTS = Path(__file__).with_name("tuning.json")


def parse_args(argv=None):
    """A quick check must name its own --checkpoints, --states and --out, so it can neither read short-trained
    targets as the real ones, nor fill the real run's states, nor overwrite the committed results."""
    parser = argparse.ArgumentParser(description="The penalty arm's tuning at every sparsity (week 3, task B6).")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2), help="training processes")
    parser.add_argument("--steps", type=int, help="override the config's steps, for a quick check only")
    parser.add_argument("--restarts", type=int, help="override the config's restarts, for a quick check only")
    parser.add_argument("--grid-points", type=int, help="override the config's grid, for a quick check only")
    parser.add_argument("--checkpoints", type=Path, help=f"B5's adversarial models (default {CHECKPOINTS})")
    parser.add_argument("--states", type=Path, help=f"each tuning model's FPD (default {STATES})")
    parser.add_argument("--out", type=Path, help=f"the JSON results (default {RESULTS})")
    args = parser.parse_args(argv)
    quick = any(v is not None for v in (args.steps, args.restarts, args.grid_points))
    if quick and None in (args.checkpoints, args.states, args.out):
        parser.error("--steps, --restarts and --grid-points need --checkpoints, --states and --out")
    return argparse.Namespace(**{**vars(args), "checkpoints": args.checkpoints or CHECKPOINTS,
                                 "states": args.states or STATES, "out": args.out or RESULTS})


def targets(settings, checkpoints):
    """Each sparsity's adversarial models' FPD by restart and digest, from B5's files, which must all exist."""
    jobs = grid_jobs("adversarial", settings)
    missing = missing_jobs(jobs, settings, checkpoints)
    if missing:
        raise SystemExit(f"{len(missing)} of B5's {len(jobs)} adversarial models are not saved yet; run B5 first")
    by_sparsity = {}
    for job in jobs:
        path = weights_path(checkpoints, job)
        model, _ = load_model(path, settings, job)
        cell = by_sparsity.setdefault(job.sparsity_index, {"sparsity": job.sparsity, "restarts": {}})
        cell["restarts"][job.restart] = {"fpd": superposition(model), "weights_sha256": file_sha256(path)}
    for cell in by_sparsity.values():
        cell["mean_fpd"] = statistics.fmean(r["fpd"] for r in cell["restarts"].values())
    return by_sparsity


def sparsity_record(k, cell, tuning, penalty):
    result = tuning.result
    return {
        "sparsity_index": k,
        "sparsity": cell["sparsity"],
        "target": {"mean_fpd": cell["mean_fpd"],
                   "adversarial_by_restart": {str(r): v for r, v in sorted(cell["restarts"].items())}},
        "converged": result.converged,
        "coefficient": result.coefficient,
        "mean_fpd": result.mean_fpd,
        "gap": result.mean_fpd / result.target_fpd - 1,
        "steps": [{"step": i, "coefficient": s.coefficient,
                   "fpd_by_seed": {str(seed): fpd[seed] for seed in penalty.tuning_seeds},
                   "mean_fpd": s.mean_fpd, "gap": s.gap}
                  for i, (s, fpd) in enumerate(zip(result.steps, tuning.fpd_by_step, strict=True), start=1)],
    }


def main(argv=None):
    args = parse_args(argv)
    settings = ToySettings.from_config(load()["toy"])
    overrides = {k: v for k, v in (("steps", args.steps), ("restarts", args.restarts),
                                   ("grid_points", args.grid_points)) if v is not None}
    settings = dataclasses.replace(settings, **overrides)
    penalty = PenaltySettings.from_config(load()["toy_penalty"])
    single_thread()

    cells = targets(settings, args.checkpoints)
    print(f"targets read from {len(cells)} sparsities x {settings.restarts} adversarial restarts; tuning on "
          f"{args.workers} processes", flush=True)
    start = time.perf_counter()

    def on_done(k, tuning):
        result = tuning.result
        print(f"S={cells[k]['sparsity']:.4f}: {'converged' if result.converged else 'NOT converged'} in "
              f"{len(result.steps)} steps at {result.coefficient:.4g} (FPD {result.mean_fpd:.4f}, target "
              f"{result.target_fpd:.4f}); {(time.perf_counter() - start) / 60:.1f} min", flush=True)

    evaluate = partial(tuning_fpd, settings=settings, states=args.states)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=single_thread) as pool:
        results = tune_all({k: c["mean_fpd"] for k, c in cells.items()}, {k: c["sparsity"] for k, c in cells.items()},
                           penalty, evaluate, pool, on_done)

    by_sparsity = [sparsity_record(k, cells[k], results[k], penalty) for k in sorted(results)]
    output = {
        "task": "Week 3 B6: the penalty arm's coefficient at every sparsity, by the registered tuning rule",
        "rule": "docs/prereg.md, the weight-penalty arm's tuning and inclusion rule; iuha.toy.penalty.tune",
        "recorded_on_tuning_models": "FPD only",
        "code": code_version(("src", "config.toml", "scripts/toy")),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "platform": platform.platform(), "torch_threads_per_process": 1},
        "settings": dataclasses.asdict(settings),
        "penalty_settings": dataclasses.asdict(penalty),
        "tuning_models": sum(len(r["steps"]) for r in by_sparsity) * len(penalty.tuning_seeds),
        "not_converged": [r["sparsity_index"] for r in by_sparsity if not r["converged"]],
        "coefficients": [r["coefficient"] for r in by_sparsity],
        "by_sparsity": by_sparsity,
    }
    args.out.write_text(json.dumps(json_safe(output), indent=2) + "\n")
    print(f"\nwritten to {args.out}\n\n[toy_penalty_tuned]\ncoefficients = {json.dumps(output['coefficients'])}")
    if output["not_converged"]:
        print(f"NOT converged, to post: sparsity indices {output['not_converged']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
