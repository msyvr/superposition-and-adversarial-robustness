"""The helpers of scripts/toy/week2_b3/p3.py, whose committed P3 record depends on them."""

import dataclasses
import importlib.util
import json

import pytest
import torch

from iuha.config import ROOT, load
from iuha.measures.count import CONDITIONS, AEConfig
from iuha.toy.p3 import P3Settings, spearman
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import Job, train_and_save

SCRIPT = ROOT / "scripts" / "toy" / "week2_b3" / "p3.py"
spec = importlib.util.spec_from_file_location("p3_script", SCRIPT)
p3_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p3_script)

QUICK = AEConfig(max_epochs=2, n_fit_rows=64)
SMALL = {"count_codes": 200, "count_dictionary_size": 16, "count_seeds": [1001, 1002], "p3_spearman": 0.9}


def fits(raw, seeds=(1001, 1002)):
    """Six fits whose raw count is raw at every seed, and other conditions offset from it."""
    return [{"condition": c, "seed": s, "count": raw + 10 * i, "stopped_early": True, "epochs_run": 60 + i,
             "seconds": 1.0} for i, c in enumerate(CONDITIONS) for s in seeds]


def test_a_quick_check_needs_its_own_states_and_out():
    with pytest.raises(SystemExit):
        p3_script.parse_args(["--max-epochs", "2"])
    with pytest.raises(SystemExit):
        p3_script.parse_args(["--restarts", "1", "--states", "x"])
    args = p3_script.parse_args(["--restarts", "1", "--states", "x", "--out", "y.json"])
    assert str(args.states) == "x" and str(args.out) == "y.json"


def test_the_real_run_writes_the_committed_record_and_states_outside_git():
    args = p3_script.parse_args([])
    assert args.out == p3_script.RESULTS
    assert args.states.is_relative_to(ROOT / "states")


def test_model_rows_take_each_conditions_mean_over_seeds():
    jobs = [Job("standard", 0, 0.0, 1), Job("standard", 1, 0.5, 1)]
    records = [{"fits": fits(3.0)}, {"fits": fits(5.0)}]
    rows = p3_script.model_rows(jobs, records, {(0, 1): {"stored_count": 20}, (1, 1): {"stored_count": 40}})
    assert [(r["stored_count"], r["count_raw"], r["count_rescale"], r["count_standardize"]) for r in rows] == [
        (20, 3.0, 13.0, 23.0), (40, 5.0, 15.0, 25.0)]


def test_recorded_correlations_say_why_one_is_undefined_instead_of_stopping():
    rows = [{"stored_count": s, "count_raw": r, "count_rescale": 7.0, "count_standardize": r, "fits": fits(r)}
            for s, r in [(20, 1.0), (40, 2.0), (98, 3.0)]]
    recorded = p3_script.correlations(rows, (1001, 1002))
    assert recorded["by_condition"]["raw"] == pytest.approx(1.0)
    assert recorded["by_condition"]["rescale"].startswith("undefined")
    assert recorded["raw_by_seed"] == {"1001": pytest.approx(1.0), "1002": pytest.approx(1.0)}


def test_spearman_refuses_counts_that_never_vary():
    with pytest.raises(ValueError, match="same for every model"):
        spearman([7.0, 7.0, 7.0], [1, 2, 3])


def test_by_sparsity_summarizes_over_restarts():
    rows = [{"sparsity_index": 0, "sparsity": 0.0, "stored_count": s, **{f"count_{c}": v for c in CONDITIONS}}
            for s, v in [(20, 1.0), (22, 3.0)]]
    (cell,) = p3_script.by_sparsity(rows)
    assert cell["restarts"] == 2
    assert cell["stored_count_mean"] == 21 and cell["count_raw_mean"] == 2.0
    assert cell["count_raw_sd"] == pytest.approx(2 ** 0.5)


@pytest.fixture
def tiny(tmp_path):
    """One standard-arm model trained for ten steps, saved as B1 saves its models, and B1's record of its file."""
    settings = dataclasses.replace(ToySettings.from_config(load()["toy"]), steps=10)
    job = Job("standard", 29, 0.9, 1)
    torch.set_num_threads(1)
    path = train_and_save(job, settings, tmp_path / "checkpoints", torch.device("cpu"))
    b1_model = {"weights_sha256": p3_script.file_sha256(path)}
    return settings, job, tmp_path, b1_model


def test_measure_and_save_fits_once_then_reuses_the_saved_fits(tiny, monkeypatch):
    settings, job, tmp_path, b1_model = tiny
    p3 = P3Settings.from_config(SMALL)
    run = {"settings": settings, "p3": p3, "cfg": QUICK, "checkpoints": tmp_path / "checkpoints",
           "states": tmp_path / "states", "b1_model": b1_model, "reference_norm": 1.5}
    first = p3_script.measure_and_save(job, **run)
    assert [(f["condition"], f["seed"]) for f in first["fits"]] == [(c, s) for c in CONDITIONS for s in p3.count_seeds]
    monkeypatch.setattr(p3_script, "count_fits", lambda *a, **k: pytest.fail("refitted a saved model"))
    assert p3_script.measure_and_save(job, **run)["fits"] == json.loads(json.dumps(first["fits"]))


def test_saved_fits_made_with_other_settings_are_refused(tiny):
    settings, job, tmp_path, b1_model = tiny
    run = {"settings": settings, "cfg": QUICK, "checkpoints": tmp_path / "checkpoints", "states": tmp_path / "states",
           "b1_model": b1_model, "reference_norm": 1.5}
    p3_script.measure_and_save(job, p3=P3Settings.from_config(SMALL), **run)
    other = P3Settings.from_config({**SMALL, "count_seeds": [1001]})
    with pytest.raises(ValueError, match="p3_settings"):
        p3_script.measure_and_save(job, p3=other, **run)


def test_weights_other_than_b1s_file_are_refused(tiny):
    settings, job, tmp_path, _ = tiny
    with pytest.raises(ValueError, match="not the file B1 recorded"):
        p3_script.measure_and_save(job, settings, P3Settings.from_config(SMALL), QUICK, tmp_path / "checkpoints",
                                   tmp_path / "states", {"weights_sha256": "0" * 64}, 1.5)
