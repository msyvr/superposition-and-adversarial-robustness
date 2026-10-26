"""Week 2, task B1: the standard arm at every sparsity of the grid, restarts 1 to 10.

Trains each model in its own process and saves its W and b under checkpoints/toy/standard/ (never committed; the
folder is uploaded to the track's private Kaggle dataset). A model whose file exists is not retrained, so an
interrupted run resumes. Then reads every saved model and writes, beside this script:
  standard_grid.json  every readout of every model, the settings, and the mean over restarts at each sparsity;
  standard_grid.csv   the same per-model readouts, one row per model.

The standard arm alone involves no comparison between arms, so it runs before the preregistration. Vulnerability
is not read here (week 3, B4).

    uv run python scripts/toy/week2_b1/standard_grid.py

--steps and --restarts are for quick checks of the script, and need --checkpoints and --out apart from the real
ones; the committed results use the config's values.
"""

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import torch

from iuha.config import ROOT, load
from iuha.toy.readouts import readouts
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import (
    grid_jobs,
    load_model,
    missing_jobs,
    single_thread,
    train_and_save,
    weights_path,
)

ARM = "standard"
CPU = torch.device("cpu")
RESULTS = Path(__file__).with_name("standard_grid.json")
CHECKPOINTS = ROOT / "checkpoints" / "toy"
READOUTS = {
    "stored_count": "columns w[:, i] with norm at least stored_norm (0.5)",
    "fpd": "features per dimension, ||W||_F^2 / 20, the hidden width",
    "interference": "squared-dot interference, the mean of (w_i . w_j)^2 over feature pairs i != j",
    "fixed_energy_interference": "the squared-dot interference over the square of the mean squared column norm",
    "worst_case_cosine_stored_mean": "the mean over stored features of M_i = G_ii / sqrt(sum_j G_ij^2), G = W^T W",
    "code_mean_norm": "the mean of ||W x|| over measure_batches batches of batch_size clean inputs at the model's "
    "sparsity, drawn from seed measure_seed_offset + restart with nothing drawn between batches (week 1's measure() "
    "draws attack noise between batches, so its inputs match these in the first batch only)",
    "code_unit_std": "each hidden unit's standard deviation over the same inputs (n - 1 denominator), 20 values",
}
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
    parser = argparse.ArgumentParser(description="The standard arm on the full grid (week 2, task B1).")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2), help="training processes")
    parser.add_argument("--steps", type=int, help="override the config's steps, for a quick check only")
    parser.add_argument("--restarts", type=int, help="override the config's restarts, for a quick check only")
    parser.add_argument("--checkpoints", type=Path, help=f"where W and b go (default {CHECKPOINTS})")
    parser.add_argument("--out", type=Path, help=f"the JSON results, the CSV beside it (default {RESULTS})")
    args = parser.parse_args(argv)
    quick = args.steps is not None or args.restarts is not None
    if quick and (args.checkpoints is None or args.out is None):
        parser.error("--steps and --restarts need --checkpoints and --out, apart from the real grid's")
    return argparse.Namespace(
        **{**vars(args), "checkpoints": args.checkpoints or CHECKPOINTS, "out": args.out or RESULTS}
    )


def train_missing(jobs, settings, checkpoints, workers):
    """Trains every job without a saved file, workers at a time, printing each as it finishes."""
    missing = missing_jobs(jobs, settings, checkpoints)
    print(f"{len(jobs) - len(missing)} of {len(jobs)} models already saved; training {len(missing)} on {workers} "
          f"processes", flush=True)
    if not missing:
        return
    train = partial(train_and_save, settings=settings, out_dir=checkpoints, device=CPU)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=single_thread) as pool:
        futures = {pool.submit(train, job): job for job in missing}
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                future.result()
                job, elapsed = futures[future], time.perf_counter() - start
                remaining = elapsed / done * (len(missing) - done)
                print(f"[{done:3d}/{len(missing)}] S={job.sparsity:.4f} restart {job.restart:2d}  "
                      f"elapsed {elapsed / 60:5.1f} min, about {remaining / 60:5.1f} min left", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)  # saved models stay saved; rerunning resumes
            raise


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_grid(jobs, settings, checkpoints):
    """One row per model: its job, how it was trained, its file's digest (which ties the row to the copy on
    Kaggle), and every readout."""
    rows = []
    for job in jobs:
        path = weights_path(checkpoints, job)
        model, record = load_model(path, settings, job)
        rows.append({
            **dataclasses.asdict(job),
            "train_seconds": record["train_seconds"],
            "device": record["device"],
            "torch_version": record["torch_version"],
            "weights_sha256": file_sha256(path),
            **readouts(model, job.sparsity, job.restart, settings, CPU),
        })
    return rows


def code_version():
    """The commit the readouts ran from, and whether the toy code, config, or this task's scripts differed from it."""
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout

    try:
        head = git("rev-parse", "HEAD").strip()
        changed = git("status", "--porcelain", "--", "src", "config.toml", "scripts/toy").strip()
    except (OSError, subprocess.CalledProcessError):
        return {"git_head": None, "uncommitted_changes": None}
    return {"git_head": head, "uncommitted_changes": bool(changed)}


def mean_and_sd(values):
    """Both NaN if any restart's value is NaN (the cosine of a model that stores nothing); the sd NaN for one value."""
    if any(math.isnan(v) for v in values):
        return math.nan, math.nan
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else math.nan


def by_sparsity(rows):
    """The mean and sample standard deviation over restarts of each scalar readout, at each sparsity."""
    summary = []
    for k in sorted({r["sparsity_index"] for r in rows}):
        cell = [r for r in rows if r["sparsity_index"] == k]
        entry = {"sparsity_index": k, "sparsity": cell[0]["sparsity"], "restarts": len(cell)}
        for name in SUMMARIZED:
            entry[f"{name}_mean"], entry[f"{name}_sd"] = mean_and_sd([r[name] for r in cell])
        summary.append(entry)
    return summary


def json_safe(value):
    """NaN, which JSON cannot hold, as null."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


def write_csv(rows, path):
    columns = [k for k in rows[0] if k != "code_unit_std"]
    columns += [f"code_unit_std_{u:02d}" for u in range(len(rows[0]["code_unit_std"]))]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            units = {f"code_unit_std_{u:02d}": s for u, s in enumerate(row["code_unit_std"])}
            writer.writerow({**{k: v for k, v in row.items() if k != "code_unit_std"}, **units})


def display(path):
    """A path relative to the repository when it is inside it."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def main():
    args = parse_args()
    settings = ToySettings.from_config(load()["toy"])
    overrides = {k: v for k, v in (("steps", args.steps), ("restarts", args.restarts)) if v is not None}
    settings = dataclasses.replace(settings, **overrides)
    single_thread()
    jobs = grid_jobs(ARM, settings)

    train_missing(jobs, settings, args.checkpoints, args.workers)
    print("reading every saved model", flush=True)
    rows = read_grid(jobs, settings, args.checkpoints)
    results = {
        "task": f"Week 2 B1: the standard arm on the full grid, restarts 1 to {settings.restarts}. "
        "No comparison between arms.",
        "paper": "Gorton and Lewis (2025), arXiv:2508.17456, Section 3; readouts from the proposal's Toy sweep",
        "readouts": READOUTS,
        "seeds": "each model's training seed is its restart; its measuring seed is measure_seed_offset + restart",
        "checkpoints": f"W and b per model, {display(args.checkpoints)}/{ARM}/s{{sparsity_index}}_r{{restart}}.npz, "
        "kept in the track's private Kaggle dataset; weights_sha256 is each file's digest",
        "code": code_version(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "torch_threads_per_process": torch.get_num_threads(),
        },
        "settings": dataclasses.asdict(settings),
        "by_sparsity": by_sparsity(rows),
        "models": rows,
    }
    args.out.write_text(json.dumps(json_safe(results), indent=2) + "\n")
    write_csv(rows, args.out.with_suffix(".csv"))

    print(f"\nwritten to {args.out} and {args.out.with_suffix('.csv')}")
    print(f"{'S':>7} {'stored':>7} {'FPD':>7} {'sq-dot':>9} {'fixed-E':>8} {'M_i':>6} {'|h|':>7}")
    for s in results["by_sparsity"]:
        print(f"{s['sparsity']:7.4f} {s['stored_count_mean']:7.1f} {s['fpd_mean']:7.3f} "
              f"{s['interference_mean']:9.5f} {s['fixed_energy_interference_mean']:8.4f} "
              f"{s['worst_case_cosine_stored_mean_mean']:6.3f} {s['code_mean_norm_mean']:7.3f}")


if __name__ == "__main__":
    sys.exit(main())
