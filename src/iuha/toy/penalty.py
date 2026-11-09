"""The weight-penalty arm and its rules (the proposal's Toy sweep and decision rule; week 2, task B4).

Written by team iuha. The penalty arm is the standard arm with a plain penalty, a coefficient times ||W||_F^2, added to
its loss. The coefficient is tuned at each sparsity so the arm's FPD matches the adversarial arm's; the arm is then the
control for the weight measures, which cannot be rescaled as activations are. Two rules, registered before the arms'
grids run: the tuning (tune) and the inclusion of a sparsity (inclusion).
"""

import dataclasses
import json
import math
import os
import statistics
import time
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .data import fresh_batches
from .experiment import make_optimizer, wait_for
from .model import Model
from .sweep import PENALTY_ARM, Job, training_settings
from .utils import set_seed, superposition


@dataclass(frozen=True)
class PenaltySettings:
    bracket: tuple[float, float]
    max_steps: int
    tuning_seeds: tuple[int, ...]
    tuning_tolerance: float
    inclusion_tolerance: float

    @classmethod
    def from_config(cls, section: dict) -> "PenaltySettings":
        names = {f.name for f in dataclasses.fields(cls)}
        missing, extra = names - section.keys(), section.keys() - names
        if missing or extra:
            raise ValueError(f"[toy_penalty] keys missing: {sorted(missing)}, unexpected: {sorted(extra)}")
        return cls(**{**section, "bracket": tuple(section["bracket"]), "tuning_seeds": tuple(section["tuning_seeds"])})

    def __post_init__(self) -> None:
        if len(self.bracket) != 2 or not 0 < self.bracket[0] < self.bracket[1]:
            raise ValueError("[toy_penalty] bracket must be two coefficients, 0 < low < high")
        if not self.max_steps > 0:
            raise ValueError("[toy_penalty] max_steps must be positive")
        if not self.tuning_seeds or len(set(self.tuning_seeds)) != len(self.tuning_seeds):
            raise ValueError("[toy_penalty] tuning_seeds must be distinct, and at least one")
        for name in ("tuning_tolerance", "inclusion_tolerance"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"[toy_penalty] {name} must be in (0, 1)")


def within(value, target, tolerance) -> bool:
    """Whether value is within tolerance of target, relative to target (the gap is value / target - 1, as in P4)."""
    return abs(value / target - 1) <= tolerance


# --- the penalty ----------------------------------------------------------------------------------------------------


def penalized_loss(model, x, y, criterion, coefficient):
    """The standard loss plus coefficient times ||W||_F^2; the bias is not penalized."""
    return criterion(model(x), y) + coefficient * (model.w**2).sum()


def penalty_train(batches, criterion, optimizer, model, device, coefficient):
    """train.clean_train's loop, on the penalized loss."""
    model.train()
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        loss = penalized_loss(model, x, y, criterion, coefficient)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train_penalty_model(sparsity, seed, coefficient, settings, device):
    """Trains one penalty-arm model as experiment.train_model trains the other arms: seeded by its seed, so the three
    arms at one seed start from the same weights and see the same inputs. Returns the model and its wall time."""
    if not coefficient >= 0:
        raise ValueError(f"the penalty coefficient must be non-negative, got {coefficient}")
    set_seed(seed)
    model = Model(settings.n_features, settings.n_hidden, settings.init_std).to(device)
    optimizer = make_optimizer(model, settings.learning_rate)
    batches = fresh_batches(sparsity, settings.batch_size, settings.steps, settings.n_features)
    start = time.perf_counter()
    penalty_train(batches, nn.MSELoss(), optimizer, model, device, coefficient)
    wait_for(device)
    return model, time.perf_counter() - start


def penalty_jobs(settings):
    """The penalty arm's grid: every sparsity at restarts 1 to settings.restarts, seeded by the restart as the other
    arms are (week 3, B7)."""
    grid = settings.sparsity_grid()
    return tuple(Job(PENALTY_ARM, k, s, r) for r in range(1, settings.restarts + 1) for k, s in enumerate(grid))


# --- tuning ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TuningStep:
    coefficient: float
    mean_fpd: float
    gap: float  # mean_fpd / target - 1


@dataclass(frozen=True)
class TuningResult:
    target_fpd: float
    coefficient: float
    mean_fpd: float
    converged: bool
    steps: tuple[TuningStep, ...]


def tune(target_fpd, mean_fpd_at, settings: PenaltySettings) -> TuningResult:
    """Bisection on the log of the coefficient over settings.bracket, at most settings.max_steps steps, until
    mean_fpd_at(coefficient), the mean FPD over the tuning seeds, is within settings.tuning_tolerance of target_fpd. A
    larger penalty gives a smaller norm, so an FPD above the target raises the coefficient and one below lowers it. If
    no step is within the tolerance, the result is the closest step, marked not converged, to be posted."""
    if not target_fpd > 0:
        raise ValueError(f"the target FPD must be positive, got {target_fpd}")
    low, high = (math.log10(c) for c in settings.bracket)
    steps = []
    for _ in range(settings.max_steps):
        middle = (low + high) / 2
        coefficient = 10**middle
        fpd = mean_fpd_at(coefficient)
        steps.append(TuningStep(coefficient, fpd, fpd / target_fpd - 1))
        if within(fpd, target_fpd, settings.tuning_tolerance):
            return TuningResult(target_fpd, coefficient, fpd, True, tuple(steps))
        if fpd > target_fpd:
            low = middle
        else:
            high = middle
    closest = min(steps, key=lambda s: abs(s.gap))
    return TuningResult(target_fpd, closest.coefficient, closest.mean_fpd, False, tuple(steps))


class _Unfinished(Exception):
    def __init__(self, coefficient):
        super().__init__(coefficient)
        self.coefficient = coefficient


def next_coefficient(target_fpd, finished_mean_fpd, settings: PenaltySettings):
    """tune() replayed on the steps finished so far: the TuningResult once every step it takes is finished, else the
    coefficient whose mean FPD it needs next. finished_mean_fpd(coefficient) is that mean, or None if its tuning
    models are not all trained yet. Replaying tune() itself, rather than a copy of its loop, is what lets week 3's
    grid tune every sparsity at once and still apply the registered rule exactly (B6)."""

    def mean_fpd_at(coefficient):
        fpd = finished_mean_fpd(coefficient)
        if fpd is None:
            raise _Unfinished(coefficient)
        return fpd

    try:
        return tune(target_fpd, mean_fpd_at, settings)
    except _Unfinished as unfinished:
        return unfinished.coefficient


@dataclass(frozen=True)
class TuningTask:
    """One tuning model: a sparsity, a tuning seed, and a coefficient."""
    sparsity_index: int
    sparsity: float
    seed: int
    coefficient: float


@dataclass(frozen=True)
class SparsityTuning:
    result: TuningResult
    fpd_by_step: tuple[dict, ...]  # each step's FPD by tuning seed, in the result's step order


def tune_all(targets, sparsities, settings: PenaltySettings, evaluate, executor, on_done=None):
    """The registered tuning at every sparsity at once (week 3, B6). targets and sparsities map a sparsity index to
    the adversarial arm's ten-restart mean FPD and to the sparsity; evaluate(TuningTask) trains one tuning model and
    returns its FPD, on executor. Each sparsity's next step is next_coefficient on its finished steps, so each ends
    where tune() would alone, while the tuning models of every sparsity share the executor. on_done(index,
    SparsityTuning) is called as each sparsity finishes. A failed model cancels the queued ones and raises."""
    finished = {k: {} for k in targets}  # coefficient -> {seed: FPD}
    results, in_flight, submitted = {}, {}, set()

    def finished_mean_fpd(k):
        def mean_fpd(coefficient):
            by_seed = finished[k].get(coefficient, {})
            if len(by_seed) < len(settings.tuning_seeds):
                return None
            return statistics.fmean(by_seed[seed] for seed in settings.tuning_seeds)
        return mean_fpd

    try:
        while True:
            for k in sorted(targets.keys() - results.keys()):
                step = next_coefficient(targets[k], finished_mean_fpd(k), settings)
                if isinstance(step, TuningResult):
                    results[k] = SparsityTuning(step, tuple(dict(finished[k][s.coefficient]) for s in step.steps))
                    if on_done is not None:
                        on_done(k, results[k])
                    continue
                for seed in settings.tuning_seeds:
                    task = TuningTask(k, sparsities[k], seed, step)
                    if task not in submitted:
                        submitted.add(task)
                        in_flight[executor.submit(evaluate, task)] = task
            if not in_flight:
                return results
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                task = in_flight.pop(future)
                finished[task.sparsity_index].setdefault(task.coefficient, {})[task.seed] = future.result()
    except BaseException:
        for future in in_flight:
            future.cancel()
        raise


def tuning_path(states, task):
    """One file per tuning model; the coefficient in hexadecimal, so the name is exact (as week 2's B4)."""
    return Path(states) / f"s{task.sparsity_index:02d}_seed{task.seed}_c{float(task.coefficient).hex()}.json"


def tuning_fpd(task, settings, states):
    """One tuning model's FPD: read from its file if one exists and was made with these settings, else trained and
    saved (written whole, then renamed)."""
    path = tuning_path(states, task)
    expected = {"sparsity": task.sparsity, "seed": task.seed, "coefficient": task.coefficient,
                "training_settings": json.loads(training_settings(settings))}
    if path.exists():
        saved = json.loads(path.read_text())
        if {k: saved.get(k) for k in expected} != expected:
            raise ValueError(f"{path} was made with other settings than this run's")
        return saved["fpd"]
    model, seconds = train_penalty_model(task.sparsity, task.seed, task.coefficient, settings, torch.device("cpu"))
    record = {**expected, "fpd": superposition(model), "train_seconds": seconds, "torch_version": torch.__version__}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_name(f"{path.name}.tmp{os.getpid()}")
    partial_path.write_text(json.dumps(record, indent=1) + "\n")
    partial_path.replace(path)
    return record["fpd"]


def tuned_coefficients(section: dict, grid_points: int, tuned) -> dict[int, float]:
    """config.toml's [toy_penalty_tuned] as a map from sparsity index to coefficient, after checking it holds only
    the coefficients, one positive value per sparsity of the grid, and that they are B6's tuned ones exactly
    (tuned, from scripts/toy/week3_b6/tuning.json), so B7 trains at what the rule found."""
    if set(section) != {"coefficients"}:
        raise ValueError(f"[toy_penalty_tuned] holds only coefficients, got {sorted(section)}")
    coefficients = list(section["coefficients"])
    if len(coefficients) != grid_points or not all(c > 0 for c in coefficients):
        raise ValueError(f"[toy_penalty_tuned] needs {grid_points} positive coefficients, got {coefficients}")
    if coefficients != list(tuned):
        raise ValueError("[toy_penalty_tuned] is not B6's tuned coefficients exactly")
    return dict(enumerate(coefficients))


# --- inclusion ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Excluded:
    index: int
    sparsity: float
    gap: float  # the penalty arm's mean FPD / the adversarial arm's - 1


@dataclass(frozen=True)
class InclusionResult:
    tolerance: float
    kept: tuple[int, ...]
    excluded: tuple[Excluded, ...]


def inclusion(sparsities, penalty_mean_fpd, adversarial_mean_fpd, tolerance) -> InclusionResult:
    """Which sparsities are kept: those where the penalty arm's ten-restart mean FPD is within tolerance of the
    adversarial arm's. The excluded ones are listed with their gaps, and the same set is dropped from every arm."""
    if not len(sparsities) == len(penalty_mean_fpd) == len(adversarial_mean_fpd):
        raise ValueError("one penalty and one adversarial mean FPD per sparsity")
    kept, excluded = [], []
    for k, (s, pen, adv) in enumerate(zip(sparsities, penalty_mean_fpd, adversarial_mean_fpd, strict=True)):
        if within(pen, adv, tolerance):
            kept.append(k)
        else:
            excluded.append(Excluded(k, s, pen / adv - 1))
    return InclusionResult(tolerance, tuple(kept), tuple(excluded))
