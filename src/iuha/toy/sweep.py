"""A grid of toy models, trained one model per job and saved as each finishes, so an interrupted grid resumes.

Written by team iuha, not copied. Each model is seeded by its restart (experiment.train_model), so a job gives the
same W and b whichever process runs it and in whatever order. Each file holds W, b, its job, and the training
settings it was made with; every read checks both, so a file made with other settings, or for another job, is
refused rather than reused.
"""

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .experiment import ARMS, train_model
from .model import Model

# The settings that change a trained model, and the settings that do not. The grid's settings only choose which
# sparsity a job has, and the job is checked on every read. The rest choose how a model is measured, or which
# models to train. tests/test_toy_sweep.py checks that every setting is in exactly one of the two.
TRAINING_FIELDS = (
    "n_features",
    "n_hidden",
    "init_std",
    "attack_radius",
    "attack_norm_train",
    "attack_noise",
    "adversarial_mix",
    "steps",
    "learning_rate",
    "batch_size",
)
NON_TRAINING_FIELDS = frozenset({
    "density_max",
    "density_min",
    "grid_points",
    "attack_norm_measure",
    "measure_batches",
    "measure_seed_offset",
    "stored_norm",
    "restarts",
    "dry_run_sparsity",
})


PENALTY_ARM = "penalty"  # week 3's control arm (iuha.toy.penalty); its jobs come from penalty.penalty_jobs


@dataclass(frozen=True)
class Job:
    arm: str
    sparsity_index: int
    sparsity: float
    restart: int


def grid_jobs(arm, settings):
    """Every sparsity in the grid at restarts 1 to settings.restarts. Restart 0, the dry run, is outside it."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    grid = settings.sparsity_grid()
    return tuple(Job(arm, k, s, r) for r in range(1, settings.restarts + 1) for k, s in enumerate(grid))


def weights_path(out_dir, job):
    return Path(out_dir) / job.arm / f"s{job.sparsity_index:02d}_r{job.restart:02d}.npz"


def training_settings(settings, coefficient=None):
    """The settings that made a model. A penalty-arm model's include its coefficient (week 3, B6); the other arms'
    are as week 2 wrote them, so their files still read."""
    fields = {name: getattr(settings, name) for name in TRAINING_FIELDS}
    if coefficient is not None:
        fields["penalty_coefficient"] = coefficient
    return json.dumps(fields, sort_keys=True)


def check_coefficient(job, coefficient):
    """A penalty-arm job needs its coefficient, and no other arm takes one."""
    if job.arm == PENALTY_ARM and coefficient is None:
        raise ValueError(f"a penalty-arm job needs its coefficient: {job}")
    if job.arm != PENALTY_ARM and coefficient is not None:
        raise ValueError(f"only the penalty arm takes a coefficient, not {job.arm}")


def job_coefficient(job, coefficients):
    """The coefficient of a job's sparsity from coefficients (sparsity index to coefficient), for a penalty job."""
    return coefficients[job.sparsity_index] if job.arm == PENALTY_ARM else None


def read_saved(path, settings, job, coefficient=None):
    """The saved file's arrays, after checking that it holds this job, trained with these training settings."""
    check_coefficient(job, coefficient)
    with np.load(path) as saved:
        arrays = {name: saved[name] for name in saved.files}
    if json.loads(str(arrays["job"])) != dataclasses.asdict(job):
        raise ValueError(f"{path} holds another job: {arrays['job']}, not {dataclasses.asdict(job)}")
    if str(arrays["training_settings"]) != training_settings(settings, coefficient):
        raise ValueError(f"{path} was trained with other settings: {arrays['training_settings']}")
    return arrays


def missing_jobs(jobs, settings, out_dir, coefficients=None):
    """The jobs without a saved file. Every saved file is checked first, so a bad one stops the grid before any
    model trains, not after. coefficients maps a penalty job's sparsity index to its coefficient."""
    saved = [job for job in jobs if weights_path(out_dir, job).exists()]
    for job in saved:
        read_saved(weights_path(out_dir, job), settings, job, job_coefficient(job, coefficients))
    return [job for job in jobs if job not in saved]


def train_and_save(job, settings, out_dir, device, coefficient=None):
    """Trains the job's model unless its file exists, and saves W, b, and how it was trained. The file is written
    under a temporary name that does not end in .npz, synced to disk, and renamed when complete, so a file that
    exists is whole."""
    check_coefficient(job, coefficient)
    path = weights_path(out_dir, job)
    if path.exists():
        read_saved(path, settings, job, coefficient)
        return path
    if job.arm == PENALTY_ARM:
        # Imported here: penalty.py builds its jobs from Job, so it imports this module.
        from .penalty import train_penalty_model

        model, seconds = train_penalty_model(job.sparsity, job.restart, coefficient, settings, device)
    else:
        model, seconds = train_model(job.arm, job.sparsity, job.restart, settings, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(partial, "wb") as f:
        np.savez(
            f,
            w=model.w.detach().cpu().numpy(),
            b=model.b.detach().cpu().numpy(),
            job=json.dumps(dataclasses.asdict(job)),
            training_settings=training_settings(settings, coefficient),
            train_seconds=seconds,
            device=device.type,
            torch_version=torch.__version__,
        )
        f.flush()
        os.fsync(f.fileno())
    partial.replace(path)
    return path


def load_model(path, settings, job, coefficient=None):
    """The saved model of this job, and a record of its training time, device, and torch version."""
    saved = read_saved(path, settings, job, coefficient)
    model = Model(settings.n_features, settings.n_hidden, settings.init_std)
    with torch.no_grad():
        model.w.copy_(torch.from_numpy(saved["w"]))
        model.b.copy_(torch.from_numpy(saved["b"]))
    record = {
        "train_seconds": float(saved["train_seconds"]),
        "device": str(saved["device"]),
        "torch_version": str(saved["torch_version"]),
    }
    return model, record


def single_thread():
    """Process-pool initializer: one torch thread per process, the fastest setting for this model, and the
    setting week 1's dry run used, so its sums run in the same order."""
    torch.set_num_threads(1)
