"""Tests for src/iuha/measures/comparison.py, the comparison statistic (docs/prereg.md, "Comparison statistic")."""

import math

import pytest
import torch

from iuha.measures import comparison as K


def relu_acts(n=60, c=6, p=4, seed=0):
    """ReLU-like activations [n, c, p] with distinct channel scales, so M has no tied eigenvalues."""
    g = torch.Generator().manual_seed(seed)
    scales = torch.linspace(0.5, 3.0, c)
    return (torch.randn(n, c, p, generator=g) * scales[None, :, None] + 0.3).clamp(min=0).double()


def test_diagonal_case_matches_the_formula():
    # One row per channel, a_i * e_i with distinct a_i: M is diagonal, the eigenvectors are the axes, and the
    # totals are a_i on one side and 0 on the other, so the statistic is exp(H(a / sum a)).
    a = torch.tensor([1.0, 2.0, 3.0, 5.0], dtype=torch.float64)
    acts = torch.diag(a).unsqueeze(-1)                       # [4 images, 4 channels, 1 position]
    s = a / a.sum()
    expected = math.exp(float(-(s * s.log()).sum()))
    r = K.comparison_statistic(acts)
    assert r["statistic"] == pytest.approx(expected, rel=1e-12)
    assert r["half_directions_nonzero"] == 4
    assert r["rows"] == 4


def test_one_direction_gives_one():
    # Every row along one direction v (positive multiples): all activity on one half-direction.
    g = torch.Generator().manual_seed(1)
    v = torch.randn(5, generator=g, dtype=torch.float64)
    v /= v.norm()
    t = torch.rand(40, 3, generator=g, dtype=torch.float64) + 0.1
    acts = (t[:, None, :] * v[None, :, None])                # [40, 5, 3]
    # apply_condition hands back float32, so the other half-directions keep round-off-sized totals
    assert K.comparison_statistic(acts)["statistic"] == pytest.approx(1.0, abs=1e-4)


def test_unchanged_under_the_global_rescale():
    acts = relu_acts()
    raw = K.comparison_statistic(acts, "raw")
    ref = 3.7 * raw["transform"]["mean_activation_norm"]
    rescaled = K.comparison_statistic(acts, "rescale", reference_norm=ref)
    assert rescaled["transform"]["scale"] == pytest.approx(3.7)
    assert rescaled["statistic"] == pytest.approx(raw["statistic"], rel=1e-6)   # float32 transform round-off


def test_unchanged_under_a_rotation_of_the_channels():
    acts = relu_acts()
    q, _ = torch.linalg.qr(torch.randn(6, 6, generator=torch.Generator().manual_seed(2), dtype=torch.float64))
    rotated = torch.einsum("ij,njp->nip", q, acts)
    assert K.comparison_statistic(rotated)["statistic"] == pytest.approx(
        K.comparison_statistic(acts)["statistic"], rel=1e-6)                   # float32 round-off


def test_between_one_and_twice_the_channels():
    r = K.comparison_statistic(relu_acts())
    assert 1.0 <= r["statistic"] <= 2 * 6


def test_chunk_size_does_not_matter():
    acts = relu_acts()
    assert K.comparison_statistic(acts, chunk=7)["statistic"] == pytest.approx(
        K.comparison_statistic(acts, chunk=1000)["statistic"], rel=1e-10)


def test_second_moment_is_uncentered():
    acts = torch.ones(3, 2, 2, dtype=torch.float64)          # every row (1, 1): mean (1, 1), covariance 0
    m, n = K.second_moment(acts)
    assert n == 6
    assert torch.allclose(m, torch.ones(2, 2, dtype=torch.float64))


def test_statistic_from_totals_handles_zeros():
    value, h, nonzero = K.statistic_from_totals(torch.tensor([2.0, 0.0, 2.0, 0.0]))
    assert value == pytest.approx(2.0) and h == pytest.approx(math.log(2)) and nonzero == 2


def test_standardize_runs_and_differs_from_raw():
    acts = relu_acts()
    assert K.comparison_statistic(acts, "standardize")["statistic"] != pytest.approx(
        K.comparison_statistic(acts, "raw")["statistic"], rel=1e-6)


def test_model_comparison_at_epsilon_zero_uses_clean_for_both():
    r = K.model_comparison(relu_acts(), "raw", epsilon=0.0)
    assert r["adversarial_equals_clean"] and r["statistic"] == r["clean"]["statistic"]


def test_model_comparison_averages_clean_and_adversarial():
    clean, adv = relu_acts(seed=3), relu_acts(seed=4)
    r = K.model_comparison(clean, "raw", adversarial=adv, epsilon=0.03)
    expected = (K.comparison_statistic(clean)["statistic"] + K.comparison_statistic(adv)["statistic"]) / 2
    assert r["statistic"] == pytest.approx(expected, rel=1e-12)


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        K.comparison_statistic(torch.zeros(3, 4))
    with pytest.raises(ValueError):
        K.comparison_statistic(relu_acts(), "nonsense")
    with pytest.raises(ValueError):
        K.model_comparison(relu_acts(), epsilon=0.03)
