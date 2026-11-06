"""iuha.measures.topk, the normalized TopK error (docs/prereg.md, "The normalized TopK error"; week 3, task B3).

The three tests the task list asks for come first: a global scale leaves the error unchanged within training noise; on
activations built from a known sparse dictionary with k active atoms the error falls near zero at that k; and the
error formula gives a hand-computed value. The rest pin the reconstruction, the stopping rule, and the conditions.
"""

import dataclasses
import itertools
import math

import pytest
import torch

from iuha.measures import topk
from iuha.measures.topk import (
    TopKConfig,
    TopKSAE,
    fit_topk,
    fraction_unexplained,
    measure_topk,
)

CPU = torch.device("cpu")
QUIET = {"device": CPU, "log": lambda *_: None}


def sparse_codes(n_rows, n_channels, n_atoms, k, seed, positions=1):
    """Activations [images, channels, positions] built from n_atoms random unit atoms, k active per row with
    coefficients uniform on [1, 2], plus a fixed offset, as a ReLU network's activations have a mean."""
    g = torch.Generator().manual_seed(seed)
    atoms = torch.randn(n_atoms, n_channels, generator=g)
    atoms = atoms / atoms.norm(dim=1, keepdim=True)
    rows = n_rows * positions
    chosen = torch.rand(rows, n_atoms, generator=g).argsort(dim=1)[:, :k]
    coefficients = 1 + torch.rand(rows, k, generator=g)
    x = torch.einsum("rk,rkc->rc", coefficients, atoms[chosen]) + 0.5
    return x.reshape(n_rows, positions, n_channels).permute(0, 2, 1).contiguous()


# --- the three tests the task list asks for -------------------------------------------------------------------------


def test_a_global_scale_leaves_the_error_unchanged_within_training_noise():
    acts = sparse_codes(4000, 16, 32, 4, seed=0)
    cfg = TopKConfig(batch_size=256)
    errors = [measure_topk(acts * c, seed, 4, "raw", cfg=cfg, **QUIET)["error"] for c in (1.0, 7.0)
              for seed in (1, 2)]
    seed_spread = abs(errors[0] - errors[1]) + abs(errors[2] - errors[3])
    assert abs((errors[0] + errors[1]) - (errors[2] + errors[3])) / 2 <= max(seed_spread, 0.01)


def test_the_error_falls_near_zero_at_the_dictionarys_k():
    """48 atoms in 32 channels, 3 active per row. The registered settings are sized for a real stage's 160,000 rows;
    20,000 rows need more steps, so this trains longer at a higher rate. A few atoms stay unrecovered, with AuxK as
    without it (the residual left is small), so the error at k = 3 settles near 0.025 (k = 1 near 0.40)."""
    acts = sparse_codes(20000, 32, 48, 3, seed=0)
    cfg = TopKConfig(batch_size=512, learning_rate=2e-3, max_epochs=150, tolerance=1e-4, stop_early=True)
    at_k = measure_topk(acts, 1, 3, "raw", cfg=cfg, **QUIET)["error"]
    below_k = measure_topk(acts, 1, 1, "raw", cfg=cfg, **QUIET)["error"]
    assert at_k < 0.05
    assert below_k > 8 * at_k


def test_the_error_formula_against_a_hand_computed_pair():
    # rows (1, 2) and (3, 6): mean (2, 4), so sum ||x - mean||^2 = (1 + 4) + (1 + 4) = 10.
    # reconstructions (1, 1) and (3, 5): sum ||x - x_hat||^2 = 1 + 1 = 2. Error 2 / 10.
    x = torch.tensor([[1.0, 2.0], [3.0, 6.0]])
    x_hat = torch.tensor([[1.0, 1.0], [3.0, 5.0]])
    assert fraction_unexplained(x, x_hat) == pytest.approx(0.2)


# --- the reconstruction ---------------------------------------------------------------------------------------------


def identity_sae(k, b_pre=(0.0, 0.0, 0.0, 0.0), b_enc=(0.0, 0.0, 0.0, 0.0)):
    """Four channels, four latents, W_enc = W_dec = I: each latent reads and writes one channel."""
    sae = TopKSAE(4, 4, k, b_pre=torch.tensor(b_pre))
    with torch.no_grad():
        sae.w_enc.copy_(torch.eye(4))
        sae.w_dec.copy_(torch.eye(4))
        sae.b_enc.copy_(torch.tensor(b_enc))
    return sae


def test_topk_keeps_the_k_largest_and_relu_zeroes_a_negative_one():
    # pre-activations (3, -1, 2, -5): the three largest are 3, 2, -1, and the ReLU zeroes -1
    z = identity_sae(3).encode(torch.tensor([[3.0, -1.0, 2.0, -5.0]]))
    assert z.tolist() == [[3.0, 0.0, 2.0, 0.0]]


def test_exactly_k_latents_are_active_when_every_pre_activation_is_positive():
    z = identity_sae(2).encode(torch.tensor([[1.0, 4.0, 3.0, 2.0]]))
    assert z.tolist() == [[0.0, 4.0, 3.0, 0.0]]


def test_the_reconstruction_is_the_registered_formula():
    """x_hat = W_dec · TopK_k(W_enc (x - b_pre) + b_enc) + b_pre, by hand: x - b_pre = (2, 0, 3, -1), plus b_enc
    (0.5, 0, 0, 0) gives (2.5, 0, 3, -1); TopK at k = 2 keeps 2.5 and 3; adding b_pre back gives (3.5, 1, 4, 1)."""
    sae = identity_sae(2, b_pre=(1.0, 1.0, 1.0, 1.0), b_enc=(0.5, 0.0, 0.0, 0.0))
    x_hat = sae(torch.tensor([[3.0, 1.0, 4.0, 0.0]]))
    assert x_hat.tolist() == [[3.5, 1.0, 4.0, 1.0]]


def test_b_pre_starts_at_the_per_channel_mean_of_the_training_rows():
    """At a zero learning rate nothing moves, so the trained model's own b_pre is where it started."""
    acts = sparse_codes(500, 8, 16, 2, seed=3)
    rows = topk.to_rows(acts)
    sae, _ = fit_topk(rows, 2, seed=1, cfg=TopKConfig(max_epochs=1, learning_rate=0.0), **QUIET)
    assert torch.allclose(sae.b_pre.detach(), rows.mean(dim=0), atol=1e-6)


def test_the_latent_count_is_the_expansion_times_the_channels():
    acts = sparse_codes(300, 8, 16, 2, seed=3)
    sae, _ = fit_topk(topk.to_rows(acts), 2, seed=1, cfg=TopKConfig(max_epochs=1), **QUIET)
    assert sae.n_latents == 8 * 8


@pytest.mark.parametrize("k", [0, 65])
def test_k_must_be_between_one_and_the_latent_count(k):
    with pytest.raises(ValueError, match="k"):
        TopKSAE(8, 64, k, b_pre=torch.zeros(8))


# --- training -------------------------------------------------------------------------------------------------------


def test_with_early_stopping_training_stops_when_the_loss_changes_by_less_than_the_tolerance():
    acts = sparse_codes(2000, 8, 16, 2, seed=4)
    cfg = TopKConfig(batch_size=128, tolerance=0.5, stop_early=True)
    _, record = fit_topk(topk.to_rows(acts), 2, seed=1, cfg=cfg, **QUIET)
    losses = record["epoch_losses"]
    assert record["stopped_early"] and record["epochs_run"] == len(losses) < 50
    assert abs(losses[-1] / losses[-2] - 1) < 0.5
    assert all(abs(b / a - 1) >= 0.5 for a, b in itertools.pairwise(losses[:-1]))


def test_training_runs_at_most_max_epochs():
    acts = sparse_codes(500, 8, 16, 2, seed=4)
    _, record = fit_topk(topk.to_rows(acts), 2, seed=1, cfg=TopKConfig(max_epochs=3, tolerance=1e-12), **QUIET)
    assert record["epochs_run"] == 3 and not record["stopped_early"]


def test_by_default_every_epoch_runs_and_the_rules_epoch_is_only_recorded():
    """docs/prereg.md, November 5, 2026: the 1 percent rule stops no scientific fit. A tolerance this loss crosses
    early shows that the default config runs on past it."""
    acts = sparse_codes(2000, 8, 16, 2, seed=4)
    _, record = fit_topk(topk.to_rows(acts), 2, seed=1, cfg=TopKConfig(batch_size=128, tolerance=0.5, max_epochs=6),
                         **QUIET)
    assert record["epochs_run"] == 6 and not record["stopped_early"]
    assert record["rule_epoch"] is not None and record["rule_epoch"] < 6


def test_a_fit_given_no_config_runs_all_50_epochs():
    """The path a scientific caller takes: measure_topk and model_topk with cfg=None build TopKConfig()."""
    acts = sparse_codes(500, 8, 16, 2, seed=4)
    fit = measure_topk(acts, 1, 2, "raw", **QUIET)["fit"]
    assert fit["epochs_run"] == 50 and not fit["stopped_early"]


def test_a_seed_gives_the_same_fit_twice():
    acts = sparse_codes(800, 8, 16, 2, seed=5)
    first, second = (measure_topk(acts, 7, 2, "raw", cfg=TopKConfig(max_epochs=3), **QUIET) for _ in range(2))
    assert first["error"] == second["error"]


def test_the_contract_defaults():
    cfg = TopKConfig()
    assert (cfg.expansion, cfg.batch_size, cfg.learning_rate, cfg.max_epochs, cfg.tolerance) == (8, 4096, 5e-4, 50,
                                                                                                  0.01)
    assert (cfg.aux_k, cfg.aux_coefficient) == (512, 1.0)  # Appendix B: 512 and 1
    assert cfg.stop_early is False  # docs/prereg.md, November 5, 2026: every scientific fit runs all 50 epochs
    assert topk.K_VALUES == (8, 16, 32) and topk.PRIMARY_K == 16
    assert topk.CONDITIONS == ("standardize", "rescale")


# --- the error and the conditions -----------------------------------------------------------------------------------


def test_the_error_over_every_position_of_every_image():
    """Every image x position row enters the error, in chunks that give the same sums as one pass (to float32
    round-off: a chunk's matrix products sum in another order)."""
    acts = sparse_codes(300, 8, 16, 2, seed=6, positions=4)
    result = measure_topk(acts, 1, 2, "raw", cfg=TopKConfig(max_epochs=2), **QUIET)
    assert result["rows"] == 300 * 4
    sae, _ = fit_topk(topk.to_rows(acts), 2, seed=1, cfg=TopKConfig(max_epochs=2), **QUIET)
    rows = topk.to_rows(acts)
    whole = fraction_unexplained(rows, sae(rows).detach())
    assert topk.reconstruction_error(sae, rows, CPU, chunk=7) == pytest.approx(whole, rel=1e-6)


def test_measure_topk_applies_the_condition_before_fitting():
    acts = sparse_codes(400, 8, 16, 2, seed=7)
    result = measure_topk(acts, 1, 2, "rescale", reference_norm=10.0, cfg=TopKConfig(max_epochs=1), **QUIET)
    assert result["transform"]["scale"] == pytest.approx(10.0 / result["transform"]["mean_activation_norm"])
    standardized = measure_topk(acts, 1, 2, "standardize", cfg=TopKConfig(max_epochs=1), **QUIET)
    assert standardized["transform"]["condition"] == "standardize"


def test_measure_topk_refuses_an_unknown_condition_and_a_rescale_without_a_reference():
    acts = sparse_codes(100, 8, 16, 2, seed=8)
    with pytest.raises(ValueError, match="reference_norm"):
        measure_topk(acts, 1, 2, "rescale", cfg=TopKConfig(max_epochs=1), **QUIET)
    with pytest.raises(ValueError, match="condition"):
        measure_topk(acts, 1, 2, "centered", cfg=TopKConfig(max_epochs=1), **QUIET)


def test_constant_inputs_have_no_variance_to_explain():
    with pytest.raises(ValueError, match="variance"):
        fraction_unexplained(torch.ones(4, 3), torch.ones(4, 3))


def test_model_topk_fits_every_k_and_seed_and_averages_the_seeds():
    acts = sparse_codes(300, 8, 16, 2, seed=9)
    cfg = dataclasses.replace(TopKConfig(), max_epochs=1)
    result = topk.model_topk(acts, seeds=(1, 2), ks=(2, 4), condition="standardize", cfg=cfg, **QUIET)
    assert [(f["k"], f["seed"]) for f in result["fits"]] == [(2, 1), (2, 2), (4, 1), (4, 2)]
    for k in (2, 4):
        expected = sum(f["error"] for f in result["fits"] if f["k"] == k) / 2
        assert math.isclose(result["error"][k], expected)


# --- failures that must not pass silently ----------------------------------------------------------------------------


def test_a_fit_whose_loss_is_not_finite_raises():
    acts = sparse_codes(300, 8, 16, 2, seed=10)
    with pytest.raises(ValueError, match="finite"):
        measure_topk(acts, 1, 2, "raw", cfg=TopKConfig(max_epochs=2, learning_rate=1e12), **QUIET)


def test_rows_that_are_not_finite_raise_as_such():
    x = torch.tensor([[1.0, 2.0], [float("nan"), 6.0]])
    with pytest.raises(ValueError, match="finite"):
        fraction_unexplained(x, x)


@pytest.mark.parametrize("change", [{"max_epochs": 0}, {"batch_size": 0}, {"expansion": 0}, {"learning_rate": -1.0},
                                    {"tolerance": 0.0}, {"tolerance": 1.0}, {"aux_k": 0},
                                    {"aux_coefficient": -1.0}])
def test_a_config_out_of_range_is_refused(change):
    with pytest.raises(ValueError):
        TopKConfig(**change)


def test_model_topk_needs_distinct_seeds():
    acts = sparse_codes(100, 8, 16, 2, seed=11)
    for seeds in ((), (1, 1)):
        with pytest.raises(ValueError, match="seeds"):
            topk.model_topk(acts, seeds=seeds, ks=(2,), condition="raw", cfg=TopKConfig(max_epochs=1), **QUIET)


def test_every_fit_records_its_dead_latents():
    """Latents that fire on no row raise the error, and their number could differ across ε, so each fit reports
    them after training, and each epoch's training passes report theirs."""
    acts = sparse_codes(400, 8, 16, 2, seed=12)
    fit = measure_topk(acts, 1, 2, "raw", cfg=TopKConfig(max_epochs=2), **QUIET)
    assert 0 <= fit["dead_latents"] < 64
    assert len(fit["fit"]["epoch_dead_latents"]) == 2
    sae = identity_sae(1)
    assert topk.score(sae, torch.tensor([[5.0, 1.0, 0.0, 0.0], [4.0, 0.0, 2.0, 0.0]]), CPU)["dead_latents"] == 3


# --- the auxiliary loss and the unit-norm decoder (Gorton and Lewis Appendix B; Gao et al.) ------------------------


def one_direction(n_rows, n_channels, seed):
    """Rows along one direction with a little noise, so most latents never win the TopK and are dead."""
    g = torch.Generator().manual_seed(seed)
    direction = torch.zeros(n_channels)
    direction[0] = 1.0
    x = (1 + torch.rand(n_rows, 1, generator=g)) * direction + 0.01 * torch.randn(n_rows, n_channels, generator=g)
    return x.unsqueeze(-1)  # [images, channels, 1 position]


def test_the_auxiliary_loss_against_a_hand_computed_case():
    """W_enc = W_dec = I, k = 1, latent 2 dead, k_aux = 1.
    Row (3, 1, 2, 0): TopK keeps latent 0, so e = (0, 1, 2, 0); the dead latent 2 reads 2, e_hat = (0, 0, 2, 0);
    ||e - e_hat||^2 = 1. Row (0, 0, -1, 4): TopK keeps latent 3, e = (0, 0, -1, 0); latent 2 reads -1, which the ReLU
    zeroes, so e_hat = 0 and ||e - e_hat||^2 = 1. e's mean is (0, 0.5, 0.5, 0), sum ||e - e_bar||^2 = 2.5 + 2.5 = 5.
    The loss is 2 / 5."""
    sae = identity_sae(1)
    x = torch.tensor([[3.0, 1.0, 2.0, 0.0], [0.0, 0.0, -1.0, 4.0]])
    pre = sae.pre_activations(x)
    dead = torch.tensor([False, False, True, False])
    loss = topk.auxiliary_loss(sae, x, sae(x), pre, dead, aux_k=1)
    assert loss.item() == pytest.approx(0.4)


def test_the_auxiliary_loss_is_zero_when_the_residual_has_no_variance():
    sae = identity_sae(1)
    x = torch.tensor([[3.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]])
    loss = topk.auxiliary_loss(sae, x, sae(x), sae.pre_activations(x), torch.ones(4, dtype=torch.bool), aux_k=2)
    assert loss.item() == 0.0


def test_the_auxiliary_k_is_capped_at_the_dictionary_size():
    """Two channels, expansion 8: 16 latents, under top-k_aux's 512. The fit must run the auxiliary loss, not raise."""
    rows = topk.to_rows(one_direction(600, 2, seed=13))
    _, record = fit_topk(rows, 1, seed=1, cfg=TopKConfig(batch_size=128, max_epochs=3, stop_early=False), **QUIET)
    assert record["aux_k"] == 16
    assert record["epoch_dead_latents"][0] > 0  # so the auxiliary loss runs from epoch 2
    assert record["epoch_aux_losses"][1] > 0


def test_the_auxiliary_loss_starts_after_the_first_epoch():
    """A latent is dead if it fired on no row in the previous epoch, so the first epoch has no dead set."""
    rows = topk.to_rows(one_direction(600, 4, seed=14))
    _, record = fit_topk(rows, 1, seed=1, cfg=TopKConfig(batch_size=128, max_epochs=3, stop_early=False), **QUIET)
    assert record["epoch_aux_losses"][0] == 0.0
    assert record["epoch_dead_latents"][0] > 0 and record["epoch_aux_losses"][1] > 0


def test_the_auxiliary_gradient_reaches_only_the_dead_latent_it_selects():
    """As the hand-computed case, with latent 2 reading half its channel, so it under-explains the residual: AuxK
    selects latent 2 on the first row (pre-activation 1), and only latent 2's encoder row and decoder column get its
    gradient. On these synthetic sets AuxK does not lower the dead count (they have fewer directions than latents, so
    the residual is noise), so the mechanism is tested rather than an outcome."""
    sae = identity_sae(1)
    with torch.no_grad():
        sae.w_enc[2, 2] = 0.5
    x = torch.tensor([[3.0, 1.0, 2.0, 0.0], [0.0, 0.0, -1.0, 4.0]])
    pre = sae.pre_activations(x)
    topk.auxiliary_loss(sae, x, sae(x), pre, torch.tensor([False, False, True, False]), aux_k=1).backward()
    assert sae.w_enc.grad[2].abs().sum() > 0 and sae.w_dec.grad[:, 2].abs().sum() > 0
    for live in (0, 1, 3):
        assert sae.w_enc.grad[live].abs().sum() == 0 and sae.w_dec.grad[:, live].abs().sum() == 0


def test_the_decoder_step_restores_unit_columns_and_removes_the_gradient_along_them():
    sae = TopKSAE(3, 5, 2, b_pre=torch.zeros(3))
    with torch.no_grad():
        sae.w_dec.mul_(torch.tensor([0.5, 2.0, 3.0, 1.0, 0.1]))
    sae.w_dec.grad = torch.randn(3, 5, generator=torch.Generator().manual_seed(0))
    topk.unit_norm_decoder_(sae)
    assert torch.allclose(sae.w_dec.norm(dim=0), torch.ones(5), atol=1e-6)
    assert torch.allclose((sae.w_dec * sae.w_dec.grad).sum(dim=0), torch.zeros(5), atol=1e-6)


def test_a_dead_latent_that_fires_leaves_the_dead_set_at_once():
    """Latents 0 and 2 dead from the epoch before; the main TopK (k = 1) uses latent 0 on both rows (3, 1, 2, 0) and
    (4, 0, 1, 0), so AuxK may use only latent 2. Row 1: e = (0, 1, 2, 0), latent 2 gives (0, 0, 2, 0), squared error
    1; row 2: e = (0, 0, 1, 0), latent 2 gives it exactly, 0. e's spread: 0.5 + 0.5 = 1. AuxK = 1. Counting latent 0
    again would give (9 + 1 + 4) + (16 + 1) = 31."""
    sae = identity_sae(1)
    optimizer = torch.optim.Adam(sae.parameters(), lr=0.0)
    x = torch.tensor([[3.0, 1.0, 2.0, 0.0], [4.0, 0.0, 1.0, 0.0]])
    dead = torch.tensor([True, False, True, False])
    _, aux, fired = topk._epoch(sae, optimizer, x, TopKConfig(batch_size=2), dead, aux_k=1, mse_scale=1.0)
    assert aux == pytest.approx(1.0)
    assert fired.tolist() == [True, False, False, False]


def test_adam_receives_the_gradient_projected_onto_the_renormalized_columns():
    """With Adam's beta1 = 0 its first moment after one step is the gradient it was given. Columns start at twice unit
    norm, so a projection before renormalizing, or after the step, leaves a component along them."""
    rows = topk.to_rows(sparse_codes(64, 8, 16, 2, seed=19))
    torch.manual_seed(0)
    sae = TopKSAE(8, 32, 2, b_pre=rows.mean(dim=0))
    with torch.no_grad():
        sae.w_dec.mul_(2.0)
    unit = sae.w_dec.detach() / sae.w_dec.detach().norm(dim=0, keepdim=True)
    optimizer = torch.optim.Adam(sae.parameters(), lr=1e-3, betas=(0.0, 0.999))
    topk._epoch(sae, optimizer, rows, TopKConfig(batch_size=64), torch.zeros(32, dtype=torch.bool), 32, 1.0)
    given = optimizer.state[sae.w_dec]["exp_avg"]
    assert given.abs().max() > 0
    assert torch.allclose((unit * given).sum(dim=0), torch.zeros(32), atol=1e-7)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple's MPS device")
def test_the_epoch_losses_on_mps_are_the_losses():
    """On MPS, .to("cpu", torch.float64) in one call returns zeros; the losses must still be recorded."""
    rows = topk.to_rows(sparse_codes(600, 8, 16, 2, seed=20))
    _, record = fit_topk(rows, 2, 1, TopKConfig(batch_size=128, max_epochs=2, stop_early=False),
                         device=torch.device("mps"), log=lambda *_: None)
    assert all(loss > 0 for loss in record["epoch_losses"])


def test_the_decoder_columns_stay_near_unit_norm_through_training():
    """At a high rate, unconstrained columns drift far from unit norm; held to the sphere before every step, they are
    off by at most one step after the last."""
    rows = topk.to_rows(sparse_codes(2000, 8, 16, 2, seed=16))
    sae, _ = fit_topk(rows, 2, 1, TopKConfig(batch_size=128, learning_rate=1e-2, max_epochs=5, stop_early=False),
                      **QUIET)
    assert (sae.w_dec.detach().norm(dim=0) - 1).abs().max() < 0.05


def test_the_training_loss_is_the_fraction_of_variance_unexplained():
    """Gao et al. scale the squared error by the rows' variance, so the auxiliary weight means the same at every
    activation scale. At a zero rate nothing moves, so the first epoch's loss is the initial model's error, and the
    same at x1 and x7."""
    acts = sparse_codes(512, 8, 16, 2, seed=17)
    cfg = TopKConfig(batch_size=128, max_epochs=1, learning_rate=0.0)
    losses, errors = [], []
    for c in (1.0, 7.0):
        rows = topk.to_rows(acts * c)
        sae, record = fit_topk(rows, 2, 1, cfg, **QUIET)
        losses.append(record["epoch_losses"][0])
        errors.append(topk.reconstruction_error(sae, rows, CPU))
    assert losses[0] == pytest.approx(errors[0], rel=1e-5)
    assert losses[1] == pytest.approx(losses[0], rel=1e-4)


# --- the stopping rule, for the stopping check -----------------------------------------------------------------------


def test_the_rule_stops_at_the_first_epoch_whose_loss_changed_by_less_than_the_tolerance():
    assert topk.stopping_epoch([1.0, 0.5, 0.45, 0.449, 0.4489], 0.01) == 4
    assert topk.stopping_epoch([1.0, 0.5, 0.25], 0.01) is None
    assert topk.stopping_epoch([1.0], 0.01) is None
    assert topk.stopping_epoch([1.0, 0.0, 0.0], 0.01) == 3  # a loss of zero: no change from zero stops it
    assert topk.stopping_epoch([1.0, 0.0, 0.5], 0.01) is None


def test_without_early_stopping_every_epoch_runs_and_the_rules_epoch_is_recorded():
    acts = sparse_codes(2000, 8, 16, 2, seed=4)
    cfg = TopKConfig(batch_size=128, tolerance=0.5, max_epochs=6, stop_early=False)
    _, record = fit_topk(topk.to_rows(acts), 2, seed=1, cfg=cfg, **QUIET)
    assert record["epochs_run"] == 6 and not record["stopped_early"]
    assert record["rule_epoch"] == topk.stopping_epoch(record["epoch_losses"], 0.5) is not None


def test_tracking_scores_every_row_after_every_epoch():
    rows = topk.to_rows(sparse_codes(800, 8, 16, 2, seed=18))
    sae, record = fit_topk(rows, 2, 1, TopKConfig(batch_size=128, max_epochs=3, stop_early=False), track_error=True,
                           **QUIET)
    assert len(record["epoch_scores"]) == 3
    assert record["epoch_scores"][-1] == topk.score(sae, rows, CPU)
