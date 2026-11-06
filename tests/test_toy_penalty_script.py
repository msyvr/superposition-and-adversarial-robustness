"""The helpers of scripts/toy/week2_b4/tune_s09.py, whose committed tuning record depends on them."""

import dataclasses
import importlib.util
import json

import pytest

from iuha.config import ROOT, load
from iuha.toy.settings import ToySettings

SCRIPT = ROOT / "scripts" / "toy" / "week2_b4" / "tune_s09.py"
spec = importlib.util.spec_from_file_location("tune_script", SCRIPT)
tune_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tune_script)


@pytest.fixture
def quick():
    return dataclasses.replace(ToySettings.from_config(load()["toy"]), steps=10, batch_size=64)


def test_a_quick_check_needs_its_own_files():
    with pytest.raises(SystemExit):
        tune_script.parse_args(["--steps", "10", "--states", "s", "--out", "o.json"])
    args = tune_script.parse_args(["--steps", "10", "--checkpoints", "c", "--states", "s", "--out", "o.json"])
    assert (str(args.checkpoints), str(args.states), str(args.out)) == ("c", "s", "o.json")


def test_the_target_is_the_restart_zero_adversarial_model_at_the_last_grid_point():
    settings = ToySettings.from_config(load()["toy"])
    job = tune_script.target_job(settings)
    assert (job.arm, job.sparsity_index, job.sparsity, job.restart) == ("adversarial", 29, 0.9, 0)


def test_the_dry_run_records_the_targets_fpd():
    job = tune_script.target_job(ToySettings.from_config(load()["toy"]))
    assert tune_script.dry_run_fpd(job) == pytest.approx(3.7642, abs=1e-4)


def test_a_tuning_models_fpd_is_trained_once_then_read(quick, tmp_path, monkeypatch):
    job = tune_script.target_job(quick)
    first = tune_script.tuning_fpd(101, 1e-3, job, quick, tmp_path)
    monkeypatch.setattr(tune_script, "train_penalty_model", lambda *a, **k: pytest.fail("retrained a saved model"))
    assert tune_script.tuning_fpd(101, 1e-3, job, quick, tmp_path) == first


def test_a_tuning_file_made_with_other_settings_is_refused(quick, tmp_path):
    job = tune_script.target_job(quick)
    tune_script.tuning_fpd(101, 1e-3, job, quick, tmp_path)
    path = tune_script.tuning_path(tmp_path, job, 101, 1e-3)
    saved = json.loads(path.read_text())
    path.write_text(json.dumps({**saved, "training_settings": {**saved["training_settings"], "steps": 11}}))
    with pytest.raises(ValueError, match="other settings"):
        tune_script.tuning_fpd(101, 1e-3, job, quick, tmp_path)
