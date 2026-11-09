"""Training a toy grid in processes and reading it back, for week 3's arms (tasks B5 to B8).

Written by team iuha. Week 2's scripts/toy/week2_b1/standard_grid.py did the same for the standard arm alone; its
code is left as it ran, since its committed results cite it, and the parts every arm needs are here. A model whose
file exists is never retrained, so an interrupted grid resumes, and every file is checked against its job and
training settings when read (iuha.toy.sweep).
"""

import dataclasses
import hashlib
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import torch

from .penalty import penalty_jobs
from .readouts import readouts
from .sweep import (
    PENALTY_ARM,
    grid_jobs,
    job_coefficient,
    load_model,
    missing_jobs,
    single_thread,
    train_and_save,
    weights_path,
)
from .utils import superposition

CPU = torch.device("cpu")


def sparsity_major(jobs):
    """The jobs with every restart of a sparsity together, lowest sparsity first, so a sparsity's ten-restart
    mean is ready as soon as its last restart finishes."""
    return sorted(jobs, key=lambda job: (job.sparsity_index, job.restart))


def run_in_pool(tasks, function, workers, describe):
    """function(task) for every task, workers processes at a time, printing describe(task) as each finishes. Returns
    the results in task order. On any error the queued tasks are cancelled; finished ones keep whatever they saved."""
    results, start = {}, time.perf_counter()
    if not tasks:
        return []
    with ProcessPoolExecutor(max_workers=workers, initializer=single_thread) as pool:
        futures = {pool.submit(function, task): i for i, task in enumerate(tasks)}
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                i = futures[future]
                results[i] = future.result()
                elapsed = time.perf_counter() - start
                remaining = elapsed / done * (len(tasks) - done)
                print(f"[{done:3d}/{len(tasks)}] {describe(tasks[i])}  elapsed {elapsed / 60:5.1f} min, "
                      f"about {remaining / 60:5.1f} min left", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    return [results[i] for i in range(len(tasks))]


def describe_job(job):
    return f"{job.arm} S={job.sparsity:.4f} restart {job.restart:2d}"


def train_job(job, settings, checkpoints, coefficients):
    """train_and_save on the CPU at the job's coefficient, if it has one (a top-level function, so it pickles)."""
    return train_and_save(job, settings, checkpoints, CPU, job_coefficient(job, coefficients))


def train_missing(jobs, settings, checkpoints, workers, coefficients=None):
    """Trains every job without a saved file on the CPU, sparsity-major. Returns how many it trained. coefficients
    maps a penalty job's sparsity index to its coefficient."""
    missing = sparsity_major(missing_jobs(jobs, settings, checkpoints, coefficients))
    print(f"{len(jobs) - len(missing)} of {len(jobs)} models already saved; training {len(missing)} on {workers} "
          f"processes", flush=True)
    train = partial(train_job, settings=settings, checkpoints=checkpoints, coefficients=coefficients)
    run_in_pool(missing, train, workers, describe_job)
    return len(missing)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(jobs, settings, checkpoints, coefficients=None, measure=readouts):
    """One row per model: its job, how it was trained (a penalty model's coefficient too), its file's digest, and
    measure's readouts, week 2's (B1) unless given."""
    rows = []
    for job in jobs:
        path = weights_path(checkpoints, job)
        coefficient = job_coefficient(job, coefficients)
        model, record = load_model(path, settings, job, coefficient)
        rows.append({
            **dataclasses.asdict(job),
            **({"coefficient": coefficient} if coefficient is not None else {}),
            **record,
            "weights_sha256": file_sha256(path),
            **measure(model, job.sparsity, job.restart, settings, CPU),
        })
    return rows


def mean_and_sd(values):
    """Both NaN if any value is NaN (the cosine of a model that stores nothing); the sd NaN for one value."""
    if any(math.isnan(v) for v in values):
        return math.nan, math.nan
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else math.nan


def by_sparsity(rows, names):
    """The mean and sample standard deviation over restarts of each named readout, at each sparsity."""
    summary = []
    for k in sorted({r["sparsity_index"] for r in rows}):
        cell = [r for r in rows if r["sparsity_index"] == k]
        entry = {"sparsity_index": k, "sparsity": cell[0]["sparsity"], "restarts": len(cell)}
        for name in names:
            entry[f"{name}_mean"], entry[f"{name}_sd"] = mean_and_sd([r[name] for r in cell])
        summary.append(entry)
    return summary


def json_safe(value):
    """NaN, which JSON cannot hold, as null, at any depth."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(v) for v in value]
    return value


def arm_fpd(arm, settings, checkpoints, coefficients=None):
    """Each sparsity's models of one arm, from their files, which must all exist: each restart's FPD and digest, and
    the mean over restarts. The tuning's targets (B6) and the inclusion check (B7) are both read this way."""
    jobs = penalty_jobs(settings) if arm == PENALTY_ARM else grid_jobs(arm, settings)
    missing = missing_jobs(jobs, settings, checkpoints, coefficients)
    if missing:
        raise SystemExit(f"{len(missing)} of the {arm} arm's {len(jobs)} models are not saved yet")
    cells = {}
    for job in jobs:
        path = weights_path(checkpoints, job)
        model, _ = load_model(path, settings, job, job_coefficient(job, coefficients))
        cell = cells.setdefault(job.sparsity_index, {"sparsity": job.sparsity, "restarts": {}})
        cell["restarts"][job.restart] = {"fpd": superposition(model), "weights_sha256": file_sha256(path)}
    for cell in cells.values():
        cell["mean_fpd"] = statistics.fmean(r["fpd"] for r in cell["restarts"].values())
    return cells
