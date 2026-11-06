"""The week 2 readouts of a trained toy model (proposal, Toy sweep), each against a code built by hand."""

import dataclasses
import math

import pytest
import torch

from iuha.config import load
from iuha.toy.data import fresh_batches
from iuha.toy.experiment import train_model
from iuha.toy.model import Model
from iuha.toy.readouts import (
    code_statistics,
    fixed_energy_interference,
    readouts,
    stored_count,
    stored_worst_case_cosine,
    worst_case_cosine,
)
from iuha.toy.settings import ToySettings
from iuha.toy.utils import interference, set_seed, superposition

CPU = torch.device("cpu")


@pytest.fixture
def settings():
    return ToySettings.from_config(load()["toy"])


@pytest.fixture
def quick(settings):
    return dataclasses.replace(settings, steps=200, batch_size=64, measure_batches=2)


def model_with(columns):
    """A 20 x 100 model whose first columns are the given vectors (padded with zeros) and whose others are zero."""
    model = Model(n_features=100, n_hidden=20, init_std=0.01)
    with torch.no_grad():
        model.w.zero_()
        for i, column in enumerate(columns):
            model.w[: len(column), i] = torch.tensor(column)
    return model


def random_model(seed=0, scale=1.0):
    torch.manual_seed(seed)
    model = Model(n_features=100, n_hidden=20, init_std=0.3)
    with torch.no_grad():
        model.w.mul_(scale)
    return model


def test_config_sets_the_stored_count_threshold(settings):
    assert settings.stored_norm == 0.5


@pytest.mark.parametrize("value", [0, -0.5])
def test_settings_reject_a_nonpositive_stored_count_threshold(value):
    with pytest.raises(ValueError):
        ToySettings.from_config({**load()["toy"], "stored_norm": value})


def test_stored_count_counts_columns_with_norm_at_least_the_threshold():
    model = model_with([[0.5], [0.0, 0.49], [0.6, 0.8], [0.0, 0.0, 2.0]])  # norms 0.5, 0.49, 1, 2
    assert stored_count(model, min_norm=0.5) == 3
    assert stored_count(model, min_norm=1.5) == 1


def test_fixed_energy_interference_by_hand():
    # Two identical unit columns: (w_0 . w_1)^2 = 1 for each of the two ordered pairs, over 100 * 99 pairs; the
    # mean squared column norm is 2 / 100.
    model = model_with([[1.0], [1.0]])
    expected = (2 / (100 * 99)) / (2 / 100) ** 2
    assert math.isclose(fixed_energy_interference(model), expected, rel_tol=1e-6)


def test_fixed_energy_interference_is_zero_for_orthogonal_columns():
    model = model_with([[1.0 if row == i else 0.0 for row in range(20)] for i in range(20)])
    assert fixed_energy_interference(model) == 0.0


def test_fixed_energy_interference_ignores_scale_while_squared_dot_scales_by_its_fourth_power():
    base, scaled = random_model(scale=1.0), random_model(scale=3.0)
    assert math.isclose(fixed_energy_interference(scaled), fixed_energy_interference(base), rel_tol=1e-5)
    assert math.isclose(interference(scaled), 3.0**4 * interference(base), rel_tol=1e-4)


def test_worst_case_cosine_by_hand_for_two_features_sharing_a_dimension():
    # w_0 = (2, 0) and w_1 = (0.6, 0.8): G = [[4, 1.2], [1.2, 1]], so M_0 = 4 / sqrt(16 + 1.44), M_1 = 1 / sqrt(2.44).
    cosines = worst_case_cosine(model_with([[2.0, 0.0], [0.6, 0.8]]))
    assert math.isclose(cosines[0].item(), 4 / math.sqrt(17.44), rel_tol=1e-6)
    assert math.isclose(cosines[1].item(), 1 / math.sqrt(2.44), rel_tol=1e-6)


def test_worst_case_cosine_is_one_for_a_feature_orthogonal_to_every_other():
    cosines = worst_case_cosine(model_with([[1.0 if row == i else 0.0 for row in range(20)] for i in range(20)]))
    assert torch.allclose(cosines[:20], torch.ones(20, dtype=cosines.dtype))


def test_worst_case_cosine_is_undefined_for_an_empty_column():
    assert torch.isnan(worst_case_cosine(model_with([[1.0]]))[1])


def test_worst_case_cosine_does_not_change_with_scale():
    assert torch.allclose(worst_case_cosine(random_model(scale=0.3)), worst_case_cosine(random_model()), rtol=1e-5)


def test_stored_worst_case_cosine_averages_stored_features_with_every_overlap_in_the_denominator():
    # w_2 = (0, 0.1) is below the threshold, so it is not averaged, but its overlap with w_1 enters M_1.
    model = model_with([[1.0, 0.0], [0.6, 0.8], [0.0, 0.1]])
    m0, m1 = 1 / math.sqrt(1 + 0.36), 1 / math.sqrt(0.36 + 1 + 0.08**2)
    assert math.isclose(stored_worst_case_cosine(model, min_norm=0.5), (m0 + m1) / 2, rel_tol=1e-6)


def test_stored_worst_case_cosine_is_undefined_when_nothing_is_stored():
    assert math.isnan(stored_worst_case_cosine(model_with([[0.1]]), min_norm=0.5))


def test_code_statistics_read_the_hidden_code_on_inputs_from_the_measuring_seed(quick):
    # W copies the first 20 features into the code, so the code is those features of the measuring inputs.
    model = model_with([[1.0 if row == i else 0.0 for row in range(20)] for i in range(20)])
    stats = code_statistics(model, sparsity=0.5, restart=3, settings=quick, device=CPU)

    set_seed(quick.measure_seed_offset + 3)
    batches = fresh_batches(0.5, quick.batch_size, quick.measure_batches, quick.n_features)
    code = torch.cat([x for x, _ in batches])[:, :20].double()
    assert math.isclose(stats["code_mean_norm"], code.norm(dim=1).mean().item(), rel_tol=1e-9)
    assert stats["code_unit_std"] == pytest.approx(code.std(dim=0).tolist(), rel=1e-9)
    assert len(stats["code_unit_std"]) == 20


def test_code_statistics_scale_with_the_weights(quick):
    base = code_statistics(random_model(), sparsity=0.5, restart=1, settings=quick, device=CPU)
    doubled = code_statistics(random_model(scale=2.0), sparsity=0.5, restart=1, settings=quick, device=CPU)
    assert math.isclose(doubled["code_mean_norm"], 2 * base["code_mean_norm"], rel_tol=1e-5)
    assert doubled["code_unit_std"] == pytest.approx([2 * s for s in base["code_unit_std"]], rel=1e-5)


def test_readouts_collect_every_week_2_readout_of_a_trained_model(quick):
    model, _ = train_model("standard", 0.9, restart=1, settings=quick, device=CPU)
    row = readouts(model, 0.9, restart=1, settings=quick, device=CPU)
    assert row["stored_count"] == stored_count(model, quick.stored_norm)
    assert row["fpd"] == superposition(model)
    assert row["interference"] == interference(model)
    assert row["fixed_energy_interference"] == fixed_energy_interference(model)
    assert row["code_mean_norm"] > 0 and len(row["code_unit_std"]) == quick.n_hidden
    stored_mean = row["worst_case_cosine_stored_mean"]
    assert (0 < stored_mean <= 1) if row["stored_count"] else math.isnan(stored_mean)
    # Vulnerability waits for week 3 (B4): reading it beside the other arms is what the preregistration precedes.
    assert not {"vulnerability", "attacked_error", "attacked_over_clean"} & row.keys()
