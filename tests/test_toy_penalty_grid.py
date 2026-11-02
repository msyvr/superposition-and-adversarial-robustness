"""The penalty arm on the grid: its jobs, and its files, which carry their coefficient (week 3, B6 and B7)."""

import dataclasses
import statistics
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from iuha.config import load
from iuha.toy.grid import arm_fpd, read_rows, train_missing
from iuha.toy.penalty import (
    PenaltySettings,
    TuningResult,
    TuningTask,
    next_coefficient,
    penalty_jobs,
    train_penalty_model,
    tune,
    tune_all,
    tuned_coefficients,
)
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import (
    grid_jobs,
    load_model,
    missing_jobs,
    train_and_save,
    weights_path,
)

CPU = torch.device("cpu")


@pytest.fixture
def quick():
    settings = ToySettings.from_config(load()["toy"])
    return dataclasses.replace(settings, steps=5, restarts=2, grid_points=2)


def test_penalty_jobs_cover_the_grid_as_the_other_arms_do(quick):
    jobs = penalty_jobs(quick)
    adversarial = grid_jobs("adversarial", quick)
    assert {j.arm for j in jobs} == {"penalty"}
    assert [(j.sparsity_index, j.sparsity, j.restart) for j in jobs] == [
        (j.sparsity_index, j.sparsity, j.restart) for j in adversarial]


def test_a_penalty_file_holds_the_model_its_coefficient_trains(quick, tmp_path):
    job = penalty_jobs(quick)[1]
    path = train_and_save(job, quick, tmp_path, CPU, coefficient=1e-3)
    model, _ = load_model(path, quick, job, coefficient=1e-3)
    expected, _ = train_penalty_model(job.sparsity, job.restart, 1e-3, quick, CPU)
    assert torch.equal(model.w, expected.w.detach()) and torch.equal(model.b, expected.b.detach())
    assert path == weights_path(tmp_path, job) and path.parent.name == "penalty"


def test_a_penalty_file_is_refused_at_another_coefficient(quick, tmp_path):
    job = penalty_jobs(quick)[0]
    train_and_save(job, quick, tmp_path, CPU, coefficient=1e-3)
    with pytest.raises(ValueError, match="other settings"):
        load_model(weights_path(tmp_path, job), quick, job, coefficient=2e-3)
    with pytest.raises(ValueError, match="other settings"):
        train_and_save(job, quick, tmp_path, CPU, coefficient=2e-3)


def test_a_penalty_job_needs_a_coefficient_and_the_other_arms_refuse_one(quick, tmp_path):
    with pytest.raises(ValueError, match="coefficient"):
        train_and_save(penalty_jobs(quick)[0], quick, tmp_path, CPU)
    with pytest.raises(ValueError, match="coefficient"):
        train_and_save(grid_jobs("standard", quick)[0], quick, tmp_path, CPU, coefficient=1e-3)


def test_the_other_arms_files_are_unchanged_by_the_coefficient_field(quick, tmp_path):
    """A standard or adversarial file written before week 3 still reads: no coefficient enters its settings."""
    job = grid_jobs("standard", quick)[0]
    path = train_and_save(job, quick, tmp_path, CPU)
    load_model(path, quick, job)


def test_the_grid_trains_and_reads_the_penalty_arm_at_each_sparsitys_coefficient(quick, tmp_path):
    jobs = penalty_jobs(quick)
    coefficients = {0: 1e-4, 1: 1e-2}
    assert train_missing(jobs, quick, tmp_path, workers=2, coefficients=coefficients) == len(jobs)
    assert missing_jobs(jobs, quick, tmp_path, coefficients=coefficients) == []
    rows = read_rows(jobs, quick, tmp_path, coefficients=coefficients)
    assert [r["coefficient"] for r in rows] == [coefficients[j.sparsity_index] for j in jobs]
    with pytest.raises(ValueError, match="other settings"):
        missing_jobs(jobs, quick, tmp_path, coefficients={0: 1e-4, 1: 1e-3})


# --- the tuning, replayed from the models finished so far (B6) -------------------------------------------------------


def test_next_coefficient_asks_for_tunes_steps_in_order_and_ends_with_its_result():
    """Feeding next_coefficient one finished step at a time gives tune()'s steps and result exactly, so the grid's
    scheduler runs the registered rule."""
    penalty = PenaltySettings.from_config(load()["toy_penalty"])

    def fpd_at(coefficient):  # falls with the coefficient, as a penalty on ||W||^2 makes FPD fall
        return 4.0 / (1 + 300 * coefficient)

    direct = tune(2.5, fpd_at, penalty)
    finished, asked = {}, []
    while not isinstance(step := next_coefficient(2.5, finished.get, penalty), TuningResult):
        asked.append(step)
        finished[step] = fpd_at(step)
    assert asked == [s.coefficient for s in direct.steps]
    assert step == direct


def test_next_coefficient_reports_a_rule_that_never_converges():
    penalty = PenaltySettings.from_config(load()["toy_penalty"])
    finished = {}
    while not isinstance(step := next_coefficient(9.0, finished.get, penalty), TuningResult):
        finished[step] = 4.0  # no coefficient reaches the target
    assert not step.converged and len(step.steps) == penalty.max_steps


def test_tune_all_gives_each_sparsity_tunes_own_result():
    """Every sparsity tuned at once, each seed's model a task, ends where tune() ends on each sparsity alone."""
    penalty = PenaltySettings.from_config(load()["toy_penalty"])
    targets = {0: 1.05, 1: 2.5, 2: 3.9, 3: 9.0}  # 3 never converges: no coefficient raises FPD above 4

    def fpd(task):
        bias = {101: -0.01, 102: 0.0, 103: 0.01}[task.seed]
        return (4.0 + bias) / (1 + 300 * task.coefficient * (1 + task.sparsity_index / 10))

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = tune_all(targets, {k: k / 10 for k in targets}, penalty, fpd, pool)
    for k, target in targets.items():
        def mean_fpd(c, k=k):
            return statistics.fmean(fpd(TuningTask(k, k / 10, s, c)) for s in penalty.tuning_seeds)
        assert results[k].result == tune(target, mean_fpd, penalty)
        assert set(results[k].fpd_by_step[0]) == set(penalty.tuning_seeds)
    assert not results[3].result.converged


def test_tune_all_stops_on_a_failed_model():
    penalty = PenaltySettings.from_config(load()["toy_penalty"])

    def fails(task):
        raise RuntimeError("a model failed")

    with ThreadPoolExecutor(max_workers=2) as pool, pytest.raises(RuntimeError, match="failed"):
        tune_all({0: 2.0}, {0: 0.5}, penalty, fails, pool)


# --- the tuned coefficients and each arm's FPD (B7) ------------------------------------------------------------------


def test_arm_fpd_reads_each_restarts_fpd_and_digest_and_the_mean(quick, tmp_path):
    jobs = penalty_jobs(quick)
    coefficients = {0: 1e-4, 1: 1e-2}
    train_missing(jobs, quick, tmp_path, workers=2, coefficients=coefficients)
    cells = arm_fpd("penalty", quick, tmp_path, coefficients)
    assert sorted(cells) == [0, 1]
    for cell in cells.values():
        assert sorted(cell["restarts"]) == [1, 2]
        assert cell["mean_fpd"] == pytest.approx(statistics.fmean(r["fpd"] for r in cell["restarts"].values()))
        assert all(len(r["weights_sha256"]) == 64 for r in cell["restarts"].values())


def test_arm_fpd_refuses_an_arm_with_models_missing(quick, tmp_path):
    with pytest.raises(SystemExit, match="not saved"):
        arm_fpd("adversarial", quick, tmp_path)


def test_tuned_coefficients_map_each_sparsity_to_its_coefficient():
    assert tuned_coefficients({"coefficients": [1e-3, 2e-4]}, 2, [1e-3, 2e-4]) == {0: 1e-3, 1: 2e-4}


@pytest.mark.parametrize("section, tuned", [
    ({"coefficients": [1e-3]}, [1e-3]),                     # one per sparsity of a two-point grid
    ({"coefficients": [1e-3, -2e-4]}, [1e-3, -2e-4]),       # positive
    ({"coefficients": [1e-3, 2e-4], "x": 1}, [1e-3, 2e-4]),  # no other keys
    ({"coefficients": [1e-3, 2e-4]}, [1e-3, 3e-4]),         # the config must be B6's result exactly
])
def test_tuned_coefficients_refuse_a_list_that_is_not_b6s_for_this_grid(section, tuned):
    with pytest.raises(ValueError):
        tuned_coefficients(section, 2, tuned)
