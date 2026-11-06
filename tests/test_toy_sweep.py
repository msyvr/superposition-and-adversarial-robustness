"""The toy grid's jobs, and the saving and loading of each trained model's W and b."""

import dataclasses
import math

import pytest
import torch

from iuha.config import load
from iuha.toy import sweep as sweep_module
from iuha.toy.experiment import train_model
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import (
    NON_TRAINING_FIELDS,
    TRAINING_FIELDS,
    Job,
    grid_jobs,
    load_model,
    missing_jobs,
    train_and_save,
    weights_path,
)

CPU = torch.device("cpu")


@pytest.fixture
def settings():
    return ToySettings.from_config(load()["toy"])


@pytest.fixture
def quick(settings):
    return dataclasses.replace(settings, steps=200, batch_size=64, measure_batches=2)


JOB = Job(arm="standard", sparsity_index=7, sparsity=0.5, restart=1)


def test_grid_is_every_sparsity_at_restarts_one_to_ten(settings):
    jobs = grid_jobs("standard", settings)
    assert len(jobs) == 30 * 10
    assert {j.restart for j in jobs} == set(range(1, 11))  # restart 0, the dry run, is outside the grid
    assert {j.sparsity_index for j in jobs} == set(range(30))
    grid = settings.sparsity_grid()
    assert all(math.isclose(j.sparsity, grid[j.sparsity_index]) for j in jobs)
    assert {j.arm for j in jobs} == {"standard"}


def test_grid_rejects_an_unknown_arm(settings):
    with pytest.raises(ValueError):
        grid_jobs("robust", settings)


def test_each_job_has_its_own_file(settings, tmp_path):
    paths = [weights_path(tmp_path, job) for job in grid_jobs("standard", settings)]
    assert len(set(paths)) == len(paths)
    assert weights_path(tmp_path, JOB) == tmp_path / "standard" / "s07_r01.npz"


def test_a_saved_model_reloads_with_the_trained_weights(quick, tmp_path):
    path = train_and_save(JOB, quick, tmp_path, CPU)
    model, saved = load_model(path, quick, JOB)
    trained, _ = train_model("standard", 0.5, restart=1, settings=quick, device=CPU)
    assert torch.equal(model.w, trained.w) and torch.equal(model.b, trained.b)
    assert saved["train_seconds"] > 0 and saved["device"] == "cpu" and saved["torch_version"] == torch.__version__
    assert [p.name for p in tmp_path.rglob("*")] == ["standard", "s07_r01.npz"]  # written whole, then renamed


def test_a_saved_model_is_not_retrained(quick, tmp_path, monkeypatch):
    first = train_and_save(JOB, quick, tmp_path, CPU)
    monkeypatch.setattr(sweep_module, "train_model", lambda *args: pytest.fail("retrained a saved model"))
    assert train_and_save(JOB, quick, tmp_path, CPU) == first


def test_a_saved_model_from_other_settings_is_refused(quick, tmp_path):
    path = train_and_save(JOB, quick, tmp_path, CPU)
    other = dataclasses.replace(quick, steps=quick.steps + 1)
    with pytest.raises(ValueError):
        train_and_save(JOB, other, tmp_path, CPU)
    with pytest.raises(ValueError):
        load_model(path, other, JOB)


def test_a_file_saved_for_another_job_is_refused(quick, tmp_path):
    path = train_and_save(JOB, quick, tmp_path, CPU)
    moved = weights_path(tmp_path, dataclasses.replace(JOB, restart=2))
    moved.parent.mkdir(parents=True, exist_ok=True)
    path.rename(moved)
    with pytest.raises(ValueError):
        train_and_save(dataclasses.replace(JOB, restart=2), quick, tmp_path, CPU)


def test_a_file_read_for_another_sparsity_is_refused(quick, tmp_path):
    # The file name holds the sparsity's index, not its value: a changed grid gives index 7 another sparsity.
    path = train_and_save(JOB, quick, tmp_path, CPU)
    with pytest.raises(ValueError):
        load_model(path, quick, dataclasses.replace(JOB, sparsity=0.6))


def test_missing_jobs_are_those_without_a_file(quick, tmp_path):
    later = dataclasses.replace(JOB, restart=2)
    train_and_save(JOB, quick, tmp_path, CPU)
    assert missing_jobs([JOB, later], quick, tmp_path) == [later]


def test_every_saved_file_is_checked_before_any_training(quick, tmp_path):
    train_and_save(JOB, quick, tmp_path, CPU)
    regridded = dataclasses.replace(JOB, sparsity=0.6)
    with pytest.raises(ValueError):
        missing_jobs([regridded, dataclasses.replace(JOB, restart=2)], quick, tmp_path)


def test_every_setting_is_either_training_or_not():
    names = {f.name for f in dataclasses.fields(ToySettings)}
    assert set(TRAINING_FIELDS) | NON_TRAINING_FIELDS == names
    assert not set(TRAINING_FIELDS) & NON_TRAINING_FIELDS
