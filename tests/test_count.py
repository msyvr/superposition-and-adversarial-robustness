"""Tests for iuha.measures.count. Run with:  uv run pytest -q tests/test_count.py"""
import math

import pytest
import torch
from torch import nn

from iuha.measures import count as C

FAST = C.AEConfig(max_epochs=30, patience=5, n_fit_rows=500)
CPU = torch.device("cpu")


def quiet(*_):
    pass


def toy_acts(n=200, c=8, p=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.relu(torch.randn(n, c, p, generator=g))


def scripted_loss(monkeypatch, batches_per_epoch, value_for_epoch):
    """Make fit_autoencoder see the loss value_for_epoch(epoch) while the gradients stay real.

    The weights keep training, so they move after the best epoch, but which epoch is best,
    and when patience runs out, are fixed by the script.
    """
    real = C.ae_loss
    calls = {"n": 0}

    def fake(sae, x, l1_lambda):
        total, rec, spa = real(sae, x, l1_lambda)
        epoch = calls["n"] // batches_per_epoch
        calls["n"] += 1
        value = value_for_epoch(epoch)
        return total + (value - total.detach()), rec, spa

    monkeypatch.setattr(C, "ae_loss", fake)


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
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    for r in a[:10]:                               # every drawn row exists among all rows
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


def test_standardize_guards_dead_and_constant_channels():
    acts = toy_acts()
    acts[:, 2, :] = 0.0                            # a dead ReLU channel: zero mean, zero std
    acts[:, 5, :] = 3.0                            # a constant, non-zero channel
    x, info = C.apply_condition(acts, "standardize")
    assert torch.isfinite(x).all()                 # no division by zero
    assert info["constant_channels"] == 2
    assert torch.all(x[:, 2, :] == 0)
    assert torch.all(x[:, 5, :] == 0)
    mean, std = C.channel_stats(x)
    live = [i for i in range(acts.shape[1]) if i not in (2, 5)]
    assert torch.allclose(mean[live], torch.zeros(len(live), dtype=torch.float64), atol=1e-5)
    assert torch.allclose(std[live], torch.ones(len(live), dtype=torch.float64), atol=1e-4)


def test_rescale_needs_reference():
    with pytest.raises(ValueError):
        C.apply_condition(toy_acts(), "rescale")


def unchunked_condition(acts, condition, reference_norm=None):
    """apply_condition as it was before chunking (count.py v2, October 28): whole-tensor float64 arithmetic."""
    own = C.mean_activation_norm(acts)
    if condition == "raw":
        return acts.float()
    if condition == "rescale":
        return (acts.double() * (reference_norm / own)).float()
    mean, std = C.channel_stats(acts)
    constant = std <= 1e-12 * max(float(std.max()), 1.0)
    safe_std = torch.where(constant, torch.ones_like(std), std)
    return ((acts.double() - mean[None, :, None]) / safe_std[None, :, None]).float()


@pytest.mark.parametrize("chunk", [1, 7, 100, 1000])
@pytest.mark.parametrize("condition", ["raw", "rescale", "standardize"])
def test_chunked_condition_is_bit_for_bit_the_unchunked_one(condition, chunk):
    acts = toy_acts(n=203, c=8, p=5, seed=3) * 37.0  # 203 images: no chunk size divides it evenly
    acts[:, 2, :] = 0.0                              # a dead channel
    acts[:, 5, :] = 3.0                              # a constant channel
    ref = 11.0 if condition == "rescale" else None
    x, info = C.apply_condition(acts, condition, reference_norm=ref, chunk=chunk)
    expected = unchunked_condition(acts, condition, ref)
    assert x.dtype == torch.float32 and x.shape == acts.shape
    assert torch.equal(x, expected)
    _, default_info = C.apply_condition(acts, condition, reference_norm=ref)
    assert info == default_info


@pytest.mark.parametrize("chunk", [0, -1, 1.5, True, None])
@pytest.mark.parametrize("condition", ["raw", "rescale", "standardize"])
def test_nonpositive_or_non_integer_chunk_raises(condition, chunk):
    ref = 5.0 if condition == "rescale" else None
    with pytest.raises(ValueError, match="chunk must be a positive integer"):
        C.apply_condition(toy_acts(n=10, seed=5), condition, reference_norm=ref, chunk=chunk)


def test_chunked_condition_leaves_its_input_unchanged():
    acts = toy_acts(n=50, seed=4)
    before = acts.clone()
    for condition, ref in (("rescale", 5.0), ("standardize", None)):
        C.apply_condition(acts, condition, reference_norm=ref, chunk=7)
    assert torch.equal(acts, before)


# --- the count itself ----------------------------------------------------
def test_count_uniform_and_single():
    totals = torch.zeros(32)
    totals[:5] = 2.0
    count, _, alive = C.count_from_atom_totals(totals)
    assert count == pytest.approx(5.0, rel=1e-6)
    assert alive == 5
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


# --- fitting: the two contract points ------------------------------------
@pytest.mark.parametrize("patience", [3, 7])
def test_early_stop_keeps_the_real_best_state(monkeypatch, patience):
    """Catches a shallow best-state copy and a hard-coded patience."""
    rows = torch.rand(256, 8, generator=torch.Generator().manual_seed(0))
    cfg = C.AEConfig(max_epochs=100, patience=patience, batch_size=64, n_fit_rows=256)
    best0 = 4                                      # loss improves for epochs 0..4, then stays flat
    scripted_loss(monkeypatch, batches_per_epoch=4, value_for_epoch=lambda e: 10.0 - min(e, best0))

    _, rec = C.fit_autoencoder(rows, 32, seed=0, cfg=cfg, device=CPU, log=quiet)

    assert rec["stopped_early"]
    assert rec["best_epoch"] == best0 + 1          # 1-based
    assert rec["best_epoch"] < rec["epochs_run"]
    assert rec["epochs_run"] == rec["best_epoch"] + patience
    # the weights kept moving after the best epoch...
    assert rec["final_state_checksum"] != pytest.approx(rec["best_state_checksum"], rel=1e-9)
    # ...and the state loaded at the end is the best epoch's, not the last one
    assert rec["loaded_state_checksum"] == pytest.approx(rec["best_state_checksum"], rel=1e-12)


def test_no_improving_epoch_raises(monkeypatch):
    rows = torch.rand(256, 8, generator=torch.Generator().manual_seed(0))
    cfg = C.AEConfig(max_epochs=20, patience=3, batch_size=64, n_fit_rows=256)
    scripted_loss(monkeypatch, batches_per_epoch=4, value_for_epoch=lambda e: math.nan)
    with pytest.raises(ValueError, match="no epoch improved"):
        C.fit_autoencoder(rows, 32, seed=0, cfg=cfg, device=CPU, log=quiet)


def test_same_seed_same_count():
    acts = toy_acts()
    a = C.measure_count(acts, seed=11, cfg=FAST, device=CPU, log=quiet)
    b = C.measure_count(acts, seed=11, cfg=FAST, device=CPU, log=quiet)
    c = C.measure_count(acts, seed=12, cfg=FAST, device=CPU, log=quiet)
    assert a["count"] == pytest.approx(b["count"], rel=1e-6)
    assert a["count"] != pytest.approx(c["count"], rel=1e-9)
    assert 1.0 <= a["count"] <= a["fit"]["dictionary_size"]


def test_default_config_is_the_contract():
    cfg = C.AEConfig()
    assert (cfg.l1_lambda, cfg.expansion, cfg.learning_rate) == (0.1, 4.0, 1e-3)
    assert (cfg.batch_size, cfg.max_epochs, cfg.patience, cfg.n_fit_rows) == (128, 800, 50, 10_000)


def test_toy_one_position_200_atoms():
    acts = toy_acts(n=300, c=20, p=1)
    r = C.measure_count(acts, seed=0, dictionary_size=200, cfg=FAST, device=CPU, log=quiet)
    assert r["fit"]["dictionary_size"] == 200
    assert r["positions"] == 1


# --- fits per model and condition --------------------------------------
def test_model_count_at_eps0_uses_s3_s4_on_clean():
    acts = toy_acts()
    out = C.model_count(acts, seeds=(1, 2, 3, 4), epsilon=0.0, cfg=FAST, device=CPU, log=quiet)
    assert [f["fit"]["seed"] for f in out["fits"]] == [1, 2, 3, 4]
    assert [f["input"] for f in out["fits"]] == ["clean", "clean", "adversarial", "adversarial"]
    assert out["adversarial_equals_clean"] is True
    expected = (sum(out["fit_counts"][:2]) / 2 + sum(out["fit_counts"][2:]) / 2) / 2
    assert out["count"] == pytest.approx(expected)


def test_model_count_eps_positive_uses_s1_s2_on_adversarial():
    clean = toy_acts(seed=0)
    adversarial = toy_acts(seed=1) * 2.0           # different inputs with a different norm
    out = C.model_count(clean, seeds=(1, 2, 3, 4), adversarial=adversarial, epsilon=0.01,
                        cfg=FAST, device=CPU, log=quiet)
    assert [f["fit"]["seed"] for f in out["fits"]] == [1, 2, 1, 2]
    assert [f["input"] for f in out["fits"]] == ["clean", "clean", "adversarial", "adversarial"]
    assert out["adversarial_equals_clean"] is False
    for f in out["fits"][2:]:                      # the adversarial fits saw the adversarial inputs
        assert f["transform"]["mean_activation_norm"] == pytest.approx(C.mean_activation_norm(adversarial))
    assert out["mean_activation_norm"]["adversarial"] != pytest.approx(out["mean_activation_norm"]["clean"])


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
    single = torch.cat([C.extract_activations(model, images[i:i + 1], "2") for i in range(6)])
    assert torch.allclose(acts, single, atol=1e-6)   # batched equals one image at a time
