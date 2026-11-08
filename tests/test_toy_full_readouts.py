"""iuha.toy.full_readouts: every readout of every model (week 3, B8): week 2's, vulnerability, and the count."""

import dataclasses
import math

import pytest

from iuha.config import load
from iuha.measures.count import CONDITIONS, AEConfig
from iuha.toy.full_readouts import measure_and_save, model_readouts, with_vulnerability
from iuha.toy.grid import CPU, train_missing
from iuha.toy.p3 import P3Settings
from iuha.toy.penalty import penalty_jobs
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import grid_jobs, load_model, weights_path

SHORT_AE = AEConfig(max_epochs=2)


@pytest.fixture
def quick():
    settings = ToySettings.from_config(load()["toy"])
    return dataclasses.replace(settings, steps=5, restarts=2, grid_points=2, measure_batches=2)


@pytest.fixture
def p3():
    return dataclasses.replace(P3Settings.from_config(load()["toy_p3"]), count_codes=200)


def test_model_readouts_add_the_attack_and_the_count_to_week_2s(quick, p3, tmp_path):
    job = grid_jobs("adversarial", quick)[1]
    train_missing([job], quick, tmp_path, workers=1)
    model, _ = load_model(weights_path(tmp_path, job), quick, job)
    row = model_readouts(model, job, quick, CPU, p3=p3, reference_norm=1.0, ae=SHORT_AE)
    assert {"fpd", "stored_count", "interference", "fixed_energy_interference", "code_mean_norm"} <= row.keys()
    assert row["attacked_over_clean"] == pytest.approx(row["attacked_error"] / row["clean_error"])
    assert [(f["condition"], f["seed"]) for f in row["count_fits"]] == [(c, s) for c in CONDITIONS
                                                                       for s in p3.count_seeds]
    for c in CONDITIONS:
        assert row[f"count_{c}"] == pytest.approx(math.fsum(f["count"] for f in row["count_fits"]
                                                            if f["condition"] == c) / len(p3.count_seeds))


def test_model_readouts_without_the_count(quick, tmp_path):
    job = grid_jobs("standard", quick)[0]
    train_missing([job], quick, tmp_path, workers=1)
    model, _ = load_model(weights_path(tmp_path, job), quick, job)
    row = model_readouts(model, job, quick, CPU)
    assert "count_fits" not in row and "count_raw" not in row and "attacked_over_clean" in row


def test_vulnerability_divides_by_the_same_arm_and_restarts_s0_model():
    rows = [{"arm": "adversarial", "sparsity_index": k, "restart": r, "attacked_over_clean": v}
            for k, r, v in ((0, 1, 2.0), (1, 1, 3.0), (0, 2, 4.0), (1, 2, 2.0))]
    out = with_vulnerability(rows)
    assert [o["vulnerability"] for o in out] == [1.0, 1.5, 1.0, 0.5]
    assert "vulnerability" not in rows[0]  # a new row, not the old one changed


def test_vulnerability_needs_each_restarts_s0_model():
    with pytest.raises(ValueError, match="S = 0"):
        with_vulnerability([{"arm": "standard", "sparsity_index": 1, "restart": 1, "attacked_over_clean": 2.0}])


def test_measure_and_save_reuses_a_record_only_from_the_same_model_and_settings(quick, p3, tmp_path):
    job = penalty_jobs(quick)[0]
    train_missing([job], quick, tmp_path / "ck", workers=1, coefficients={0: 1e-3})
    arguments = {"settings": quick, "checkpoints": tmp_path / "ck", "states": tmp_path / "st", "coefficient": 1e-3,
                 "p3": p3, "reference_norm": 1.0, "ae": SHORT_AE}
    first = measure_and_save(job, **arguments)
    assert measure_and_save(job, **arguments) == first
    assert first["coefficient"] == 1e-3 and len(first["weights_sha256"]) == 64
    with pytest.raises(ValueError, match="another reference_norm"):
        measure_and_save(job, **{**arguments, "reference_norm": 2.0})
