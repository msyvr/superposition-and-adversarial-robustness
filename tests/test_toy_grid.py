"""iuha.toy.grid: training a toy grid in processes, resumably, and reading it back (week 3)."""

import dataclasses
import math

import pytest

from iuha.config import load
from iuha.toy.grid import (
    by_sparsity,
    json_safe,
    mean_and_sd,
    read_rows,
    sparsity_major,
    train_missing,
)
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import Job, grid_jobs, weights_path

SUMMARIZED = ("fpd", "stored_count")


@pytest.fixture
def quick():
    """The config's toy, trained for 5 steps on two sparsities and two restarts: enough to exercise the files."""
    settings = ToySettings.from_config(load()["toy"])
    return dataclasses.replace(settings, steps=5, restarts=2, grid_points=2)


def test_sparsity_major_puts_every_restart_of_a_sparsity_together(quick):
    jobs = sparsity_major(grid_jobs("adversarial", quick))
    assert [(j.sparsity_index, j.restart) for j in jobs] == [(0, 1), (0, 2), (1, 1), (1, 2)]


def test_train_missing_trains_each_job_once_and_resumes(quick, tmp_path):
    jobs = grid_jobs("adversarial", quick)
    assert train_missing(jobs, quick, tmp_path, workers=2) == len(jobs)
    assert all(weights_path(tmp_path, j).exists() for j in jobs)
    assert train_missing(jobs, quick, tmp_path, workers=2) == 0


def test_read_rows_gives_each_model_its_digest_and_readouts(quick, tmp_path):
    jobs = grid_jobs("adversarial", quick)
    train_missing(jobs, quick, tmp_path, workers=1)
    rows = read_rows(jobs, quick, tmp_path)
    assert [(r["arm"], r["sparsity_index"], r["restart"]) for r in rows] == [
        ("adversarial", j.sparsity_index, j.restart) for j in jobs]
    assert all(len(r["weights_sha256"]) == 64 and r["fpd"] > 0 and len(r["code_unit_std"]) == 20 for r in rows)


def test_read_rows_refuses_a_file_for_another_job(quick, tmp_path):
    job = grid_jobs("adversarial", quick)[0]
    train_missing([job], quick, tmp_path, workers=1)
    other = Job("adversarial", job.sparsity_index, job.sparsity, job.restart + 5)
    weights_path(tmp_path, job).rename(weights_path(tmp_path, other))
    with pytest.raises(ValueError, match="another job"):
        read_rows([other], quick, tmp_path)


def test_mean_and_sd_over_restarts():
    assert mean_and_sd([1.0, 2.0, 3.0]) == (2.0, 1.0)
    mean, sd = mean_and_sd([5.0])
    assert mean == 5.0 and math.isnan(sd)
    assert all(math.isnan(v) for v in mean_and_sd([1.0, math.nan]))


def test_by_sparsity_summarizes_each_sparsity_over_its_restarts():
    rows = [{"sparsity_index": k, "sparsity": k / 10, "restart": r, "fpd": v, "stored_count": 2 * v}
            for k, r, v in ((1, 1, 2.0), (0, 1, 1.0), (1, 2, 4.0), (0, 2, 3.0))]
    summary = by_sparsity(rows, SUMMARIZED)
    assert [s["sparsity_index"] for s in summary] == [0, 1]
    assert summary[1]["restarts"] == 2
    assert summary[1]["fpd_mean"] == 3.0 and math.isclose(summary[1]["fpd_sd"], math.sqrt(2))
    assert summary[0]["stored_count_mean"] == 4.0


def test_json_safe_writes_nan_as_null_at_any_depth():
    assert json_safe({"a": [1.0, math.nan], "b": {"c": math.nan}}) == {"a": [1.0, None], "b": {"c": None}}
