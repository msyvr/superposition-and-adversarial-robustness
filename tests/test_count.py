"""Tests for count.py. Run with:  pytest -q test_count.py   (about a minute on CPU)."""
import math

import pytest
import torch
import torch.nn as nn

import count as C

FAST = C.AEConfig(max_epochs=30, patience=5, n_fit_rows=500)
CPU = torch.device("cpu")


def toy_acts(n=200, c=8, p=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.relu(torch.randn(n, c, p, generator=g))


# --- shapes ---------------------------------------------------------------
def test_rows_are_image_then_position():
    acts = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)   # N=2, C=3, P=4
    rows = C.to_rows(acts)
    assert rows.shape == (8, 3)
    for n in range(2):
        for p in range(4):
            assert torch.equal(rows[n * 4 + p], acts[n, :, p])


def test_from_conv_and_toy_shapes():
    assert C.from_conv(torch.zeros(5, 6, 4, 4)).shape == (5, 6, 16)
    assert C.from_conv(torch.zeros(5, 6)).shape == (5, 6, 1)


def test_draw_fit_rows_picks_real_rows_by_seed():
    acts = toy_acts()
    rows = C.to_rows(acts)
    a = C.draw_fit_rows(acts, 100, seed=3)
    b = C.draw_fit_rows(acts, 100, seed=3)
    c = C.draw_fit_rows(acts, 100, seed=4)
    assert torch.equal(a, b) and not torch.equal(a, c)
    # every drawn row exists among all rows
    for r in a[:10]:
        assert (rows == r).all(dim=1).any()


# --- statistics and conditions ---------------------------------------------
def test_mean_activation_norm():
    acts = torch.zeros(2, 2, 1)
    acts[0, :, 0] = torch.tensor([3.0, 4.0])      # norm 5
    acts[1, :, 0] = torch.tensor([0.0, 1.0])      # norm 1
    assert C.mean_activation_norm(acts) == pytest.approx(3.0)


def test_rescale_hits_reference_norm():
    acts = toy_acts()
    x, info = C.apply_condition(acts, "rescale", reference_norm=7.5)
    assert C.mean_activation_norm(x) == pytest.approx(7.5, rel=1e-5)
    assert info["scale"] == pytest.approx(7.5 / C.mean_activation_norm(acts))


def test_standardize_zero_mean_unit_std_and_constant_channel():
    acts = toy_acts()
    acts[:, 2, :] = 0.0                            # a dead channel
    x, info = C.apply_condition(acts, "standardize")
    mean, std = C.channel_stats(x)
    live = [i for i in range(acts.shape[1]) if i != 2]
    assert torch.allclose(mean[live], torch.zeros(len(live), dtype=torch.float64), atol=1e-5)
    assert torch.allclose(std[live], torch.ones(len(live), dtype=torch.float64), atol=1e-4)
    assert info["constant_channels"] == 1 and torch.all(x[:, 2, :] == 0)


def test_rescale_needs_reference():
    with pytest.raises(ValueError):
        C.apply_condition(toy_acts(), "rescale")


# --- the count itself ----------------------------------------------------
def test_count_uniform_and_single():
    totals = torch.zeros(32)
    totals[:5] = 2.0
    count, _, alive = C.count_from_atom_totals(totals)
    assert count == pytest.approx(5.0, rel=1e-6) and alive == 5
    one = torch.zeros(32)
    one[7] = 1.0
    assert C.count_from_atom_totals(one)[0] == pytest.approx(1.0, rel=1e-6)


def test_atom_totals_sum_over_positions_and_images():
    sae = C.TiedSAE(3, 3)
    with torch.no_grad():                          # encoder = identity, so z = relu(x)
        sae.encoder.weight.copy_(torch.eye(3))
        sae.encoder.bias.zero_()
    acts = torch.tensor([[[1.0, 2.0], [0.0, 0.0], [3.0, 0.0]],
                         [[0.0, 1.0], [4.0, 0.0], [0.0, 0.0]]])   # [N=2, C=3, P=2]
    totals = C.atom_totals(sae, acts, CPU)
    assert torch.allclose(totals, torch.tensor([4.0, 4.0, 3.0], dtype=torch.float64))


# --- fitting -------------------------------------------------------------
def test_same_seed_same_count_and_best_state_is_a_real_copy():
    acts = toy_acts()
    a = C.measure_count(acts, seed=11, cfg=FAST, device=CPU, log=lambda *_: None)
    b = C.measure_count(acts, seed=11, cfg=FAST, device=CPU, log=lambda *_: None)
    c = C.measure_count(acts, seed=12, cfg=FAST, device=CPU, log=lambda *_: None)
    assert a["count"] == pytest.approx(b["count"], rel=1e-6)
    assert a["count"] != pytest.approx(c["count"], rel=1e-9)
    # the weights loaded at the end are exactly the ones saved at the best epoch
    assert a["fit"]["loaded_state_checksum"] == pytest.approx(a["fit"]["best_state_checksum"], rel=1e-12)
    assert 1.0 <= a["count"] <= a["fit"]["dictionary_size"]


def test_patience_is_an_argument():
    acts = toy_acts()
    cfg = C.AEConfig(max_epochs=200, patience=1, n_fit_rows=500)
    r = C.measure_count(acts, seed=1, cfg=cfg, device=CPU, log=lambda *_: None)
    assert r["fit"]["epochs_run"] <= 200
    if r["fit"]["stopped_early"]:
        assert r["fit"]["epochs_run"] - r["fit"]["best_epoch"] >= 1


def test_toy_one_position_200_atoms():
    acts = toy_acts(n=300, c=20, p=1)
    r = C.measure_count(acts, seed=0, dictionary_size=200, cfg=FAST, device=CPU, log=lambda *_: None)
    assert r["fit"]["dictionary_size"] == 200 and r["positions"] == 1


def test_model_count_at_eps0_uses_s3_s4_on_clean():
    acts = toy_acts()
    out = C.model_count(acts, seeds=(1, 2, 3, 4), epsilon=0.0, cfg=FAST, device=CPU,
                        log=lambda *_: None)
    assert [f["fit"]["seed"] for f in out["fits"]] == [1, 2, 3, 4]
    assert [f["input"] for f in out["fits"]] == ["clean", "clean", "adversarial", "adversarial"]
    assert len(out["fit_counts"]) == 4
    expected = (sum(out["fit_counts"][:2]) / 2 + sum(out["fit_counts"][2:]) / 2) / 2
    assert out["count"] == pytest.approx(expected)


def test_model_count_eps_positive_needs_adversarial():
    with pytest.raises(ValueError):
        C.model_count(toy_acts(), seeds=(1, 2, 3, 4), epsilon=0.01, cfg=FAST, device=CPU)


# --- evaluation mode -------------------------------------------------------
def test_extract_refuses_training_mode_and_works_in_eval():
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU())
    images = torch.rand(6, 3, 5, 5)
    with pytest.raises(AssertionError):
        C.extract_activations(model, images, "2")
    C.load_for_measurement(model)
    acts = C.extract_activations(model, images, "2", batch_size=4)
    assert acts.shape == (6, 4, 25)
    # in eval mode, batched equals one image at a time
    single = torch.cat([C.extract_activations(model, images[i:i + 1], "2") for i in range(6)])
    assert torch.allclose(acts, single, atol=1e-6)
