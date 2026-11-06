"""Week 2, task B4: the weight-penalty arm's tuning rule, tested at S = 0.9.

The target is week 1's restart-0 adversarial model at S = 0.9, retrained on the corrected code; its FPD is checked
against the committed dry run's (scripts/toy/week1_b3/toy_dry_run_results.json). The penalty arm's coefficient is
tuned to that FPD by the registered rule, iuha.toy.penalty.tune: bisection on the log of the coefficient over
[1e-5, 1e-1], at most 20 steps, until the mean FPD over tuning seeds 101 to 103 is within 2 percent. The real targets, the adversarial arm's
ten-restart means, exist only in week 3.

On tuning models only FPD is recorded: their vulnerability, beside the adversarial model's, would be the comparison the
preregistration precedes. The inclusion rule needs ten-restart means of both arms, so it is tested in
tests/test_toy_penalty.py and not applied here. Restart 0 and seeds 101 to 103 are outside the grid's restarts, 1 to 10.

The target's weights go to checkpoints/toy/adversarial/ and each tuning model's FPD to states/toy/b4_tuning/ (neither
committed), so an interrupted run resumes. Writes tuning_s09.json beside this script.

    uv run python scripts/toy/week2_b4/tune_s09.py

--steps is for quick checks of the script, and needs --checkpoints, --states, and --out apart from the real ones.
"""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import torch

from iuha.config import ROOT, load
from iuha.provenance import code_version
from iuha.toy.penalty import PenaltySettings, train_penalty_model, tune
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import (
    Job,
    load_model,
    single_thread,
    train_and_save,
    training_settings,
)
from iuha.toy.utils import superposition

CPU = torch.device("cpu")
DRY_RUN = ROOT / "scripts" / "toy" / "week1_b3" / "toy_dry_run_results.json"
CHECKPOINTS = ROOT / "checkpoints" / "toy"
STATES = ROOT / "states" / "toy" / "b4_tuning"
RESULTS = Path(__file__).with_name("tuning_s09.json")


def parse_args(argv=None):
    """A quick check (--steps) must name its own --checkpoints, --states, and --out, so it can neither fill the real
    run's files with short-trained models nor overwrite the committed results."""
    parser = argparse.ArgumentParser(description="The penalty arm's tuning rule at S = 0.9 (week 2, task B4).")
    parser.add_argument("--steps", type=int, help="override the config's training steps, for a quick check only")
    parser.add_argument("--checkpoints", type=Path, help=f"the target's W and b (default {CHECKPOINTS})")
    parser.add_argument("--states", type=Path, help=f"each tuning model's FPD (default {STATES})")
    parser.add_argument("--out", type=Path, help=f"the JSON results (default {RESULTS})")
    args = parser.parse_args(argv)
    if args.steps is not None and None in (args.checkpoints, args.states, args.out):
        parser.error("--steps needs --checkpoints, --states, and --out, apart from the real run's")
    return argparse.Namespace(**{**vars(args), "checkpoints": args.checkpoints or CHECKPOINTS,
                                 "states": args.states or STATES, "out": args.out or RESULTS})


def target_job(settings):
    """The restart-0 adversarial model at the dry run's sparsity, the last point of the grid."""
    grid = settings.sparsity_grid()
    index = min(range(len(grid)), key=lambda k: abs(grid[k] - settings.dry_run_sparsity))
    if not math.isclose(grid[index], settings.dry_run_sparsity):
        raise SystemExit(f"the dry run's sparsity {settings.dry_run_sparsity} is not on the grid")
    return Job("adversarial", index, settings.dry_run_sparsity, 0)


def dry_run_fpd(job, path=DRY_RUN):
    """The committed dry run's FPD for the target's arm, sparsity, and restart, or None if it has none."""
    rows = json.loads(Path(path).read_text())["models"]
    matches = [r["fpd"] for r in rows if (r["arm"], r["sparsity"], r["restart"]) == (job.arm, job.sparsity, job.restart)]
    return matches[0] if matches else None


def tuning_path(states, job, seed, coefficient):
    """One file per tuning model; the coefficient in hexadecimal, so the name is exact."""
    return Path(states) / f"s{job.sparsity_index:02d}_seed{seed}_c{float(coefficient).hex()}.json"


def tuning_fpd(seed, coefficient, job, settings, states):
    """The FPD of the penalty-arm model at the target's sparsity with this seed and coefficient: read from its file if
    one exists and was made with these settings, else trained and saved (written whole, then renamed)."""
    path = tuning_path(states, job, seed, coefficient)
    expected = {"sparsity": job.sparsity, "seed": seed, "coefficient": coefficient,
                "training_settings": json.loads(training_settings(settings))}
    if path.exists():
        saved = json.loads(path.read_text())
        if {k: saved.get(k) for k in expected} != expected:
            raise ValueError(f"{path} was made with other settings than this run's")
        return saved["fpd"]
    model, seconds = train_penalty_model(job.sparsity, seed, coefficient, settings, CPU)
    record = {**expected, "fpd": superposition(model), "train_seconds": seconds, "torch_version": torch.__version__}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_name(f"{path.name}.tmp{os.getpid()}")
    partial_path.write_text(json.dumps(record, indent=1) + "\n")
    partial_path.replace(path)
    return record["fpd"]


def seed_fpds(pool, coefficient, seeds, job, settings, states):
    """Each tuning seed's FPD at one coefficient, the seeds trained at once."""
    fit = partial(tuning_fpd, coefficient=coefficient, job=job, settings=settings, states=states)
    futures = {seed: pool.submit(fit, seed) for seed in seeds}
    return {seed: future.result() for seed, future in futures.items()}


def report(settings, penalty, job, weights, target_fpd, recorded_fpd, result, per_seed):
    """The committed record: the target, every bisection step with each seed's FPD, and the tuned coefficient."""
    return {
        "task": "Week 2 B4: the penalty arm's tuning rule, tested at S = 0.9 against the restart-0 adversarial model",
        "code": code_version(("src", "config.toml", "scripts/toy")),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "platform": platform.platform(), "torch_threads_per_process": 1},
        "settings": dataclasses.asdict(settings),
        "penalty_settings": dataclasses.asdict(penalty),
        "target": {"job": dataclasses.asdict(job), "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                   "fpd": target_fpd, "dry_run_fpd": recorded_fpd, "matches_dry_run": target_fpd == recorded_fpd},
        "tuning": {
            "converged": result.converged, "coefficient": result.coefficient, "mean_fpd": result.mean_fpd,
            "gap": result.mean_fpd / result.target_fpd - 1,
            "steps": [{"step": i, "coefficient": s.coefficient,
                       "fpd_by_seed": {str(k): v for k, v in per_seed[s.coefficient].items()},
                       "mean_fpd": s.mean_fpd, "gap": s.gap} for i, s in enumerate(result.steps, start=1)],
        },
        "recorded_on_tuning_models": "FPD only; vulnerability beside the adversarial model's would be the comparison "
        "the preregistration precedes",
        "inclusion": "not applied: it needs the penalty and adversarial arms' ten-restart means, which exist only in "
        "week 3; the rule is iuha.toy.penalty.inclusion, tested in tests/test_toy_penalty.py",
    }


def main():
    args = parse_args()
    settings = ToySettings.from_config(load()["toy"])
    if args.steps is not None:
        settings = dataclasses.replace(settings, steps=args.steps)
    penalty = PenaltySettings.from_config(load()["toy_penalty"])
    single_thread()

    job = target_job(settings)
    print(f"target: the {job.arm} arm at S = {job.sparsity}, restart {job.restart}", flush=True)
    weights = train_and_save(job, settings, args.checkpoints, CPU)
    target, _ = load_model(weights, settings, job)
    target_fpd, recorded = superposition(target), dry_run_fpd(job)
    print(f"target FPD {target_fpd:.6f} (the dry run's: {recorded})", flush=True)

    per_seed = {}
    with ProcessPoolExecutor(max_workers=len(penalty.tuning_seeds), initializer=single_thread) as pool:
        def mean_fpd_at(coefficient):
            fpds = seed_fpds(pool, coefficient, penalty.tuning_seeds, job, settings, args.states)
            per_seed[coefficient] = fpds
            mean = sum(fpds.values()) / len(fpds)
            print(f"coefficient {coefficient:.4e}: FPD by seed {[round(v, 4) for v in fpds.values()]}, mean "
                  f"{mean:.4f}, gap {mean / target_fpd - 1:+.2%}", flush=True)
            return mean

        result = tune(target_fpd, mean_fpd_at, penalty)

    results = report(settings, penalty, job, weights, target_fpd, recorded, result, per_seed)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    state = "converged" if result.converged else "did not converge; post it"
    print(f"\ntuning {state} in {len(result.steps)} steps: coefficient {result.coefficient:.4e}, mean FPD "
          f"{result.mean_fpd:.4f} against {target_fpd:.4f} ({result.mean_fpd / target_fpd - 1:+.2%})")
    print(f"written to {args.out}")
    return 0 if result.converged else 1


if __name__ == "__main__":
    sys.exit(main())
