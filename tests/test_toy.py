"""The toy code matches Gorton and Lewis (2025), Section 3, at each place Brokttv's code differed from it."""

import dataclasses
import itertools
import math

import pytest
import torch
from torch import nn

from iuha.config import load
from iuha.toy import experiment as experiment_module
from iuha.toy import train as train_module
from iuha.toy.data import create_data, fresh_batches
from iuha.toy.experiment import make_optimizer, measure, run, train_model
from iuha.toy.model import Model
from iuha.toy.settings import ToySettings
from iuha.toy.train import L2_attack, adv_train, clean_train, mixed_loss
from iuha.toy.utils import interference, superposition

CPU = torch.device("cpu")


@pytest.fixture
def settings():
    return ToySettings.from_config(load()["toy"])


@pytest.fixture
def quick(settings):
    return dataclasses.replace(settings, steps=200, batch_size=64, measure_batches=2)


def open_model():
    """A model whose ReLUs are all open at the start, so every input has a nonzero attack gradient."""
    torch.manual_seed(0)
    model = Model(n_features=100, n_hidden=20, init_std=0.01)
    with torch.no_grad():
        model.b.fill_(0.1)
    return model


def test_config_holds_section_3_settings(settings):
    assert (settings.n_features, settings.n_hidden) == (100, 20)
    assert (settings.steps, settings.learning_rate) == (150_000, 1e-3)
    assert settings.adversarial_mix == 0.5
    assert settings.attack_radius == 0.1
    assert (settings.attack_norm_measure, settings.attack_norm_train) == ("mean", "own")
    assert settings.restarts == 10


def test_sparsity_grid_is_density_log_spaced_from_one_to_a_tenth(settings):
    grid = settings.sparsity_grid()
    densities = [1 - s for s in grid]
    assert len(grid) == 30
    assert grid[0] == 0.0
    assert math.isclose(grid[-1], 0.9)
    ratios = [b / a for a, b in itertools.pairwise(densities)]
    assert all(math.isclose(r, ratios[0]) for r in ratios)


def test_dry_run_sparsity_is_on_the_grid(settings):
    assert any(math.isclose(s, settings.dry_run_sparsity) for s in settings.sparsity_grid())


@pytest.mark.parametrize(
    "change",
    [
        {"attack_norm_train": "median"},
        {"steps": 0},
        {"steps": True},
        {"adversarial_mix": 1.5},
        {"density_min": 2.0},
        {"unexpected": 1},
    ],
)
def test_settings_reject_bad_values(change):
    section = {**load()["toy"], **change}
    with pytest.raises(ValueError):
        ToySettings.from_config(section)


def test_settings_reject_a_missing_key():
    section = {k: v for k, v in load()["toy"].items() if k != "steps"}
    with pytest.raises(ValueError):
        ToySettings.from_config(section)


def test_amplitude_is_uniform_on_zero_one_independent_of_presence():
    torch.manual_seed(0)
    x, target = create_data(sparsity=0.9, num_samples=50_000, n_features=100)
    present = x[x > 0]
    assert abs(present.numel() / x.numel() - 0.1) < 0.005
    assert present.min() < 0.01  # Brokttv's amplitudes were uniform on (S, 1]
    assert abs(present.mean().item() - 0.5) < 0.01
    assert torch.equal(x, target)


def test_training_draws_fresh_inputs_each_step():
    torch.manual_seed(0)
    batches = list(fresh_batches(sparsity=0.5, batch_size=8, steps=3, n_features=100))
    assert len(batches) == 3
    assert not torch.equal(batches[0][0], batches[1][0])
    assert batches[0][0].shape == (8, 100)


def test_fpd_divides_by_hidden_width():
    model = Model(n_features=100, n_hidden=20, init_std=0.01)
    assert model.w.shape == (20, 100)
    with torch.no_grad():
        model.w.zero_()
        for i in range(40):
            model.w[i % 20, i] = 1.0
    assert math.isclose(superposition(model), 2.0)


def test_interference_is_mean_squared_dot_product_over_distinct_features():
    model = open_model()
    w = model.w.detach()
    n = w.shape[1]
    expected = sum((w[:, i] @ w[:, j]).item() ** 2 for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    assert math.isclose(interference(model), expected, rel_tol=1e-4)


def test_interference_counts_each_ordered_pair():
    model = Model(n_features=100, n_hidden=20, init_std=0.01)
    with torch.no_grad():
        model.w.zero_()
        model.w[0, 0] = model.w[0, 1] = 1.0
    assert math.isclose(interference(model), 2 / (100 * 99), rel_tol=1e-6)  # float32


def test_optimizer_is_adam_without_weight_decay():
    optimizer = make_optimizer(Model(n_features=100, n_hidden=20, init_std=0.01), learning_rate=1e-3)
    assert type(optimizer) is torch.optim.Adam
    assert optimizer.param_groups[0]["weight_decay"] == 0
    assert optimizer.param_groups[0]["lr"] == 1e-3


def test_attack_radius_is_each_inputs_own_norm():
    model = open_model()
    x, y = create_data(0.5, 64, 100)
    x_adv = L2_attack(x, model, y, nn.MSELoss(), epsilon_factor=0.1, radius_norm="own", noise_std=1e-4)
    assert torch.allclose((x_adv - x).norm(dim=1), 0.1 * x.norm(dim=1), rtol=1e-5)


def test_attack_radius_is_the_mean_input_norm():
    model = open_model()
    x, y = create_data(0.5, 64, 100)
    x_adv = L2_attack(x, model, y, nn.MSELoss(), epsilon_factor=0.1, radius_norm="mean", noise_std=1e-4)
    radius = 0.1 * x.norm(dim=1).mean()
    assert torch.allclose((x_adv - x).norm(dim=1), radius.expand(64), rtol=1e-5)


def test_attack_moves_toward_higher_error():
    model = open_model()
    x, y = create_data(0.5, 64, 100)
    x_adv = L2_attack(x, model, y, nn.MSELoss(), epsilon_factor=0.1, radius_norm="own", noise_std=1e-4)
    with torch.no_grad():
        assert nn.MSELoss()(model(x_adv), y) > nn.MSELoss()(model(x), y)


def test_attack_leaves_parameter_gradients_untouched():
    model = open_model()
    x, y = create_data(0.5, 8, 100)
    L2_attack(x, model, y, nn.MSELoss(), epsilon_factor=0.1, radius_norm="own", noise_std=1e-4)
    assert model.w.grad is None and model.b.grad is None


def test_attack_rejects_an_unknown_norm():
    model = open_model()
    x, y = create_data(0.5, 8, 100)
    with pytest.raises(ValueError):
        L2_attack(x, model, y, nn.MSELoss(), epsilon_factor=0.1, radius_norm="max", noise_std=1e-4)


def test_mixed_loss_weights_clean_and_attacked_error():
    model = open_model()
    criterion = nn.MSELoss()
    x, y = create_data(0.5, 32, 100)
    x_adv = L2_attack(x, model, y, criterion, epsilon_factor=0.1, radius_norm="own", noise_std=1e-4)
    clean, attacked = criterion(model(x), y).item(), criterion(model(x_adv), y).item()
    assert math.isclose(mixed_loss(model, x, y, x_adv, criterion, mix=0.5).item(), (clean + attacked) / 2, rel_tol=1e-6)
    assert math.isclose(mixed_loss(model, x, y, x_adv, criterion, mix=1.0).item(), clean, rel_tol=1e-6)


@pytest.mark.parametrize("arm", ["standard", "adversarial"])
def test_training_reduces_error_and_repeats_for_a_restart(quick, arm):
    first, seconds = train_model(arm, 0.5, restart=0, settings=quick, device=CPU)
    again, _ = train_model(arm, 0.5, restart=0, settings=quick, device=CPU)
    assert seconds > 0
    assert torch.equal(first.w, again.w)
    torch.manual_seed(1)
    x, y = create_data(0.5, 1024, 100)
    untrained = Model(n_features=100, n_hidden=20, init_std=0.01)
    with torch.no_grad():
        assert nn.MSELoss()(first(x), y) < nn.MSELoss()(untrained(x), y)


def test_train_model_rejects_an_unknown_arm(quick):
    with pytest.raises(ValueError):
        train_model("robust", 0.5, restart=0, settings=quick, device=CPU)


def test_run_reports_vulnerability_against_the_same_arm_at_zero_sparsity(quick):
    rows = run((0.9, 0.0), restart=0, settings=quick, device=CPU)
    assert {(r["arm"], r["sparsity"]) for r in rows} == {
        ("standard", 0.9),
        ("standard", 0.0),
        ("adversarial", 0.9),
        ("adversarial", 0.0),
    }
    by_key = {(r["arm"], r["sparsity"]): r for r in rows}
    for arm in ("standard", "adversarial"):
        base, sparse = by_key[(arm, 0.0)], by_key[(arm, 0.9)]
        assert base["vulnerability"] == 1.0
        assert math.isclose(sparse["vulnerability"], sparse["attacked_over_clean"] / base["attacked_over_clean"])
    for row in rows:
        assert row["device"] == "cpu" and row["restart"] == 0
        assert row["train_seconds"] > 0 and row["measure_seconds"] > 0
        assert row["attacked_error"] > row["clean_error"]
        assert all(math.isfinite(row[k]) for k in ("fpd", "interference", "clean_error", "attacked_error"))


def test_run_needs_the_zero_sparsity_baseline(quick):
    with pytest.raises(ValueError):
        run((0.9,), restart=0, settings=quick, device=CPU)


def test_a_copy_of_the_settings_is_checked_too(settings):
    with pytest.raises(ValueError):
        dataclasses.replace(settings, steps=0)


def test_attack_takes_a_full_step_however_small_the_gradient():
    torch.manual_seed(0)
    model = Model(n_features=100, n_hidden=20, init_std=1e-4)  # gradients near 1e-10, under Brokttv's 1e-8 floor
    with torch.no_grad():
        model.b.fill_(0.1)
    x, y = create_data(0.5, 64, 100)
    x_adv = L2_attack(x, model, y, nn.MSELoss(), epsilon_factor=0.1, radius_norm="own", noise_std=1e-4)
    assert torch.allclose((x_adv - x).norm(dim=1), 0.1 * x.norm(dim=1), rtol=1e-4)


def test_attack_noise_moves_the_point_where_the_gradient_is_taken():
    model = open_model()
    x, y = create_data(0.5, 16, 100)

    def attacked(seed, noise_std):
        torch.manual_seed(seed)
        return L2_attack(x, model, y, nn.MSELoss(), epsilon_factor=0.1, radius_norm="own", noise_std=noise_std)

    assert torch.equal(attacked(5, 0.0), attacked(6, 0.0))
    assert not torch.equal(attacked(5, 0.1), attacked(6, 0.1))


@pytest.mark.parametrize("train_norm, measure_norm", [("own", "mean"), ("mean", "own")])
def test_training_and_measuring_each_use_their_own_radius_rule(quick, monkeypatch, train_norm, measure_norm):
    seen = []
    real = train_module.L2_attack

    def recording(*args):
        seen.append(args[5])  # radius_norm
        return real(*args)

    monkeypatch.setattr(train_module, "L2_attack", recording)
    chosen = dataclasses.replace(
        quick, steps=1, measure_batches=1, attack_norm_train=train_norm, attack_norm_measure=measure_norm
    )
    model, _ = train_model("adversarial", 0.5, restart=0, settings=chosen, device=CPU)
    measure(model, 0.5, restart=0, settings=chosen, device=CPU)
    assert seen == [train_norm, measure_norm]


def test_adversarial_training_with_an_all_clean_mix_is_standard_training(quick):
    torch.manual_seed(0)
    batches = list(fresh_batches(0.5, batch_size=64, steps=20, n_features=100))

    def trained(mix=None):
        torch.manual_seed(1)
        model = Model(n_features=100, n_hidden=20, init_std=0.01)
        optimizer = make_optimizer(model, learning_rate=1e-3)
        if mix is None:
            clean_train(batches, nn.MSELoss(), optimizer, model, CPU)
        else:
            adv_train(batches, nn.MSELoss(), optimizer, model, CPU, dataclasses.replace(quick, adversarial_mix=mix))
        return model.w.detach()

    standard = trained()
    assert torch.equal(trained(mix=1.0), standard)
    assert not torch.allclose(trained(mix=0.5), standard)


def test_measuring_draws_from_a_seed_apart_from_training(quick, monkeypatch):
    seeds = []
    real = experiment_module.set_seed

    def recording(seed):
        seeds.append(seed)
        real(seed)

    monkeypatch.setattr(experiment_module, "set_seed", recording)
    model, _ = train_model("standard", 0.5, restart=3, settings=quick, device=CPU)
    measure(model, 0.5, restart=3, settings=quick, device=CPU)
    assert seeds == [3, quick.measure_seed_offset + 3]


def test_both_arms_at_a_restart_start_from_the_same_weights(quick, monkeypatch):
    monkeypatch.setattr(experiment_module, "clean_train", lambda *args: None)
    monkeypatch.setattr(experiment_module, "adv_train", lambda *args: None)
    standard, _ = train_model("standard", 0.9, restart=2, settings=quick, device=CPU)
    adversarial, _ = train_model("adversarial", 0.9, restart=2, settings=quick, device=CPU)
    other_restart, _ = train_model("standard", 0.9, restart=3, settings=quick, device=CPU)
    assert torch.equal(standard.w, adversarial.w)
    assert not torch.equal(standard.w, other_restart.w)
