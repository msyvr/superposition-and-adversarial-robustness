"""The weight-penalty arm and its rules (week 2, task B4): the penalty, the bisection tuning, and the inclusion rule."""

import dataclasses
import math

import pytest
import torch
from torch import nn

from iuha.config import load
from iuha.toy.experiment import train_model
from iuha.toy.model import Model
from iuha.toy.penalty import (
    PenaltySettings,
    inclusion,
    penalized_loss,
    train_penalty_model,
    tune,
    within,
)
from iuha.toy.settings import ToySettings

CPU = torch.device("cpu")
CONFIG = {"bracket": [1e-5, 1e-1], "max_steps": 20, "tuning_seeds": [101, 102, 103], "tuning_tolerance": 0.02,
          "inclusion_tolerance": 0.05}


@pytest.fixture
def quick():
    return dataclasses.replace(ToySettings.from_config(load()["toy"]), steps=200, batch_size=64)


@pytest.fixture
def penalty():
    return PenaltySettings.from_config(CONFIG)


# --- settings -------------------------------------------------------------------------------------------------------


def test_settings_read_the_config():
    settings = PenaltySettings.from_config(load()["toy_penalty"])
    assert settings.bracket == (1e-5, 1e-1)
    assert settings.max_steps == 20
    assert settings.tuning_seeds == (101, 102, 103)
    assert (settings.tuning_tolerance, settings.inclusion_tolerance) == (0.02, 0.05)


@pytest.mark.parametrize(
    "change",
    [{"extra": 1}, {"bracket": [1e-1, 1e-5]}, {"bracket": [0.0, 1e-1]}, {"bracket": [1e-5]}, {"max_steps": 0},
     {"tuning_seeds": [101, 101]}, {"tuning_seeds": []}, {"tuning_tolerance": 0.0}, {"inclusion_tolerance": 1.5}],
)
def test_settings_refuse_bad_values(change):
    with pytest.raises(ValueError, match="toy_penalty"):
        PenaltySettings.from_config({**CONFIG, **change})


# --- the penalty ----------------------------------------------------------------------------------------------------


def test_the_penalty_is_the_coefficient_times_the_squared_frobenius_norm_of_w():
    torch.manual_seed(0)
    model = Model(100, 20, 0.1)
    x = torch.rand(8, 100)
    plain = nn.MSELoss()(model(x), x)
    loss = penalized_loss(model, x, x, nn.MSELoss(), coefficient=0.01)
    assert loss.item() == pytest.approx(plain.item() + 0.01 * (model.w**2).sum().item())


def test_the_penalty_leaves_the_bias_alone():
    torch.manual_seed(0)
    model = Model(100, 20, 0.1)
    x = torch.rand(8, 100)
    penalized_loss(model, x, x, nn.MSELoss(), coefficient=1.0).backward()
    with_penalty = model.b.grad.clone()
    model.zero_grad()
    nn.MSELoss()(model(x), x).backward()
    assert torch.allclose(with_penalty, model.b.grad)


def test_a_zero_penalty_trains_the_standard_arms_model(quick):
    """Same seed, same initial weights, same inputs: the penalty arm differs from the standard arm by the penalty only."""
    standard, _ = train_model("standard", 0.9, restart=2, settings=quick, device=CPU)
    unpenalized, _ = train_penalty_model(0.9, seed=2, coefficient=0.0, settings=quick, device=CPU)
    assert torch.equal(standard.w, unpenalized.w)


def test_a_larger_penalty_gives_a_smaller_norm(quick):
    weak, _ = train_penalty_model(0.9, seed=2, coefficient=1e-5, settings=quick, device=CPU)
    strong, _ = train_penalty_model(0.9, seed=2, coefficient=1e-1, settings=quick, device=CPU)
    assert (strong.w**2).sum() < (weak.w**2).sum()


# --- tuning ---------------------------------------------------------------------------------------------------------


def falling(c):
    """A stand-in for the mean FPD over the tuning seeds: it falls as the coefficient rises, as the penalty does."""
    return 5.0 - math.log10(c)


def test_tuning_bisects_the_log_coefficient_from_the_brackets_geometric_middle(penalty):
    seen = []
    tune(9.0, lambda c: seen.append(c) or falling(c), penalty)
    assert seen[0] == pytest.approx(1e-3)
    assert seen[1] == pytest.approx(10**-4)  # FPD 8 < 9 at 1e-3: too strong a penalty, so the upper end falls


def test_tuning_stops_within_the_tolerance(penalty):
    result = tune(7.0, falling, penalty)  # FPD 7 exactly at c = 1e-2
    assert result.converged
    assert within(result.mean_fpd, 7.0, penalty.tuning_tolerance)
    assert result.coefficient == pytest.approx(1e-2, rel=0.5)
    assert len(result.steps) <= penalty.max_steps
    assert result.steps[-1].coefficient == result.coefficient


def test_tuning_that_cannot_reach_its_target_reports_its_closest_step(penalty):
    """The bracket's FPDs run from 6 to 10; a target of 20 is out of reach."""
    result = tune(20.0, falling, penalty)
    assert not result.converged
    assert len(result.steps) == penalty.max_steps
    closest = min(result.steps, key=lambda s: abs(s.mean_fpd / 20.0 - 1))
    assert result.coefficient == closest.coefficient
    assert penalty.bracket[0] <= result.coefficient <= penalty.bracket[1]


def test_tuning_never_leaves_the_bracket(penalty):
    result = tune(1.0, falling, penalty)
    assert all(penalty.bracket[0] <= s.coefficient <= penalty.bracket[1] for s in result.steps)


def test_tuning_refuses_a_target_that_is_not_positive(penalty):
    with pytest.raises(ValueError):
        tune(0.0, falling, penalty)


# --- inclusion ------------------------------------------------------------------------------------------------------


def test_within_is_relative_and_includes_its_boundary():
    """Values exact in binary, so the boundary is tested, not rounding (1.05 / 1.0 - 1 is 0.05000000000000004)."""
    assert within(1.25, 1.0, 0.25) and within(0.75, 1.0, 0.25) and within(5.0, 4.0, 0.25)
    assert not within(1.2501, 1.0, 0.25)
    assert within(4.1, 4.0, 0.05) and not within(4.3, 4.0, 0.05)


def test_inclusion_keeps_sparsities_whose_penalty_fpd_is_within_five_percent():
    result = inclusion([0.3, 0.6, 0.9], penalty_mean_fpd=[1.2, 2.2, 4.0], adversarial_mean_fpd=[1.2, 2.0, 4.1],
                       tolerance=0.05)
    assert result.kept == (0, 2)
    assert [e.index for e in result.excluded] == [1]
    assert result.excluded[0].gap == pytest.approx(0.1)


def test_inclusion_refuses_unequal_lengths():
    with pytest.raises(ValueError):
        inclusion([0.3, 0.6], [1.0], [1.0, 2.0], tolerance=0.05)
