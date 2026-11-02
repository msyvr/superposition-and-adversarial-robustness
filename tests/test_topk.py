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
    20,000 rows need more steps, so this trains longer at a higher rate. Without an auxiliary loss for dead latents a
    few atoms stay unrecovered, so the error at k = 3 settles near 0.03 (k = 1 near 0.41)."""
    acts = sparse_codes(20000, 32, 48, 3, seed=0)
    cfg = TopKConfig(batch_size=512, learning_rate=2e-3, max_epochs=150, tolerance=1e-4)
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


def test_training_stops_when_the_loss_changes_by_less_than_the_tolerance():
    acts = sparse_codes(2000, 8, 16, 2, seed=4)
    _, record = fit_topk(topk.to_rows(acts), 2, seed=1, cfg=TopKConfig(batch_size=128, tolerance=0.5), **QUIET)
    losses = record["epoch_losses"]
    assert record["stopped_early"] and record["epochs_run"] == len(losses) < 50
    assert abs(losses[-1] / losses[-2] - 1) < 0.5
    assert all(abs(b / a - 1) >= 0.5 for a, b in itertools.pairwise(losses[:-1]))


def test_training_runs_at_most_max_epochs():
    acts = sparse_codes(500, 8, 16, 2, seed=4)
    _, record = fit_topk(topk.to_rows(acts), 2, seed=1, cfg=TopKConfig(max_epochs=3, tolerance=1e-12), **QUIET)
    assert record["epochs_run"] == 3 and not record["stopped_early"]


def test_a_seed_gives_the_same_fit_twice():
    acts = sparse_codes(800, 8, 16, 2, seed=5)
    first, second = (measure_topk(acts, 7, 2, "raw", cfg=TopKConfig(max_epochs=3), **QUIET) for _ in range(2))
    assert first["error"] == second["error"]


def test_the_contract_defaults():
    cfg = TopKConfig()
    assert (cfg.expansion, cfg.batch_size, cfg.learning_rate, cfg.max_epochs, cfg.tolerance) == (8, 4096, 5e-4, 50,
                                                                                                  0.01)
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
                                    {"tolerance": 0.0}, {"tolerance": 1.0}])
def test_a_config_out_of_range_is_refused(change):
    with pytest.raises(ValueError):
        TopKConfig(**change)


def test_model_topk_needs_distinct_seeds():
    acts = sparse_codes(100, 8, 16, 2, seed=11)
    for seeds in ((), (1, 1)):
        with pytest.raises(ValueError, match="seeds"):
            topk.model_topk(acts, seeds=seeds, ks=(2,), condition="raw", cfg=TopKConfig(max_epochs=1), **QUIET)


def test_every_fit_records_its_dead_latents():
    """Latents that fire on no row: without an auxiliary loss they are part of the error, so each fit reports them."""
    acts = sparse_codes(400, 8, 16, 2, seed=12)
    fit = measure_topk(acts, 1, 2, "raw", cfg=TopKConfig(max_epochs=2), **QUIET)
    assert 0 <= fit["dead_latents"] < 64
    sae = identity_sae(1)
    assert topk.score(sae, torch.tensor([[5.0, 1.0, 0.0, 0.0], [4.0, 0.0, 2.0, 0.0]]), CPU)["dead_latents"] == 3
