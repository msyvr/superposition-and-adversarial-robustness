"""Tests for src/iuha/x3.py: X3's synthetic activations x' = D'z (week 7 B1, B2)."""

import math

import pytest
import torch

from iuha import x3
from iuha.measures import count


def _sae(c: int = 8, a: int = 24, seed: int = 0, dead: tuple = ()):
    """A small tied SAE; atoms in `dead` get a bias so negative they never fire."""
    torch.manual_seed(seed)
    sae = count.TiedSAE(c, a)
    with torch.no_grad():
        sae.encoder.bias.uniform_(-0.1, 0.1)
        for i in dead:
            sae.encoder.bias[i] = -1e6
    return sae


def _acts(n: int = 5, c: int = 8, p: int = 3, seed: int = 1):
    return torch.randn(n, c, p, generator=torch.Generator().manual_seed(seed))


def _unequal(c: int = 16, n: int = 64, seed: int = 2):
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(c, n, generator=g, dtype=torch.float64)
    return d * torch.linspace(0.5, 2.0, n, dtype=torch.float64)       # columns of unequal norm, a fourfold range


# --- codes and the dictionary ---------------------------------------------------

def test_dictionary_is_the_tied_decoder():
    sae = _sae()
    d = x3.dictionary(sae.state_dict())
    assert d.shape == (8, 24)
    assert torch.equal(d, sae.encoder.weight.detach().t().double())


def test_encode_rows_matches_tied_sae():
    sae = _sae()
    rows = count.to_rows(_acts())
    w, b = sae.encoder.weight.detach(), sae.encoder.bias.detach()
    assert torch.allclose(x3.encode_rows(rows, w, b), sae.encode(rows).detach())


def test_firing_columns_excludes_atoms_that_never_fire():
    sae = _sae(dead=(3, 7, 20))
    w, b = sae.encoder.weight.detach(), sae.encoder.bias.detach()
    cols = x3.firing_columns(_acts(), w, b, chunk=2)
    assert cols.dtype == torch.long
    assert torch.equal(cols, torch.tensor(sorted(set(range(24)) - {3, 7, 20})))


# --- the three changed dictionaries ---------------------------------------------

def test_scaled_is_exact():
    d = _unequal()
    assert torch.equal(x3.scaled(d, 2.0), d * 2.0)
    with pytest.raises(ValueError):
        x3.scaled(d, 0.0)


def test_tight_frame_is_tight_and_keeps_each_columns_own_norm():
    d = _unequal()
    f, rec = x3.nearest_tight_frame_keeping_norms(d, iters=5000, tol=1e-10)
    c, _ = d.shape
    alpha = d.pow(2).sum() / c
    assert rec["converged"]
    assert torch.allclose(f.norm(dim=0), d.norm(dim=0), rtol=1e-12)                # every column's own norm, exactly
    assert torch.allclose(f @ f.t(), alpha * torch.eye(c, dtype=f.dtype), atol=1e-6 * alpha)
    assert f.pow(2).sum().item() == pytest.approx(d.pow(2).sum().item(), rel=1e-12)
    assert rec["alpha"] == pytest.approx(alpha.item())
    assert rec["tightness_error"] < 1e-6
    assert rec["frame_potential_over_tight_bound"] == pytest.approx(1.0, abs=1e-6)
    assert rec["max_relative_norm_change"] < 1e-12
    assert rec["column_norm_min"] == pytest.approx(d.norm(dim=0).min().item())
    assert rec["column_norm_max"] == pytest.approx(d.norm(dim=0).max().item())


def test_tight_frame_changes_the_angles_not_the_amplitudes():
    d = _unequal()
    f, rec = x3.nearest_tight_frame_keeping_norms(d, iters=5000, tol=1e-10)
    cosines = rec["mean_squared_cosine"]
    assert cosines["source"] == pytest.approx(x3.mean_squared_cosine(d))
    assert cosines["frame"] == pytest.approx(x3.mean_squared_cosine(f))
    assert cosines["welch_bound"] == pytest.approx(x3.welch_bound(*d.shape))
    assert cosines["welch_bound"] <= cosines["frame"] < cosines["source"]         # lower overlap, bounded by Welch
    assert not torch.allclose(f, d, atol=1e-3)


def test_tight_frame_lands_near_its_start():
    d = _unequal()
    f, rec = x3.nearest_tight_frame_keeping_norms(d, iters=5000, tol=1e-10)
    other, _ = x3.nearest_tight_frame_keeping_norms(_unequal(seed=99), iters=5000, tol=1e-10)
    assert (f - d).norm() < (other - d).norm()
    assert rec["relative_distance"] == pytest.approx(((f - d).norm() / d.norm()).item())


def test_tight_frame_fixes_a_tight_frame_of_unequal_norms():
    q, _ = torch.linalg.qr(torch.randn(8, 8, generator=torch.Generator().manual_seed(3), dtype=torch.float64))
    tight = torch.cat([1.5 * torch.eye(8, dtype=torch.float64), 0.5 * q], dim=1)   # two scaled orthonormal bases
    f, rec = x3.nearest_tight_frame_keeping_norms(tight, iters=100, tol=1e-12)
    assert torch.allclose(f, tight, atol=1e-10)
    assert rec["iterations"] <= 2 and rec["converged"]


def test_tight_frame_needs_at_least_as_many_columns_as_rows():
    with pytest.raises(ValueError, match="columns"):
        x3.nearest_tight_frame_keeping_norms(torch.randn(8, 4, dtype=torch.float64), iters=10, tol=1e-8)


def test_tight_frame_refuses_norms_no_tight_frame_can_have():
    d = _unequal(c=8, n=16)
    d[:, 0] *= 100.0                           # one column holds more than a 1/C share of the energy
    with pytest.raises(ValueError, match="no tight frame"):
        x3.nearest_tight_frame_keeping_norms(d, iters=10, tol=1e-8)


def _with_largest_share(share: float, c: int = 8, n: int = 24):
    """A dictionary whose first column's squared norm is `share` times the energy over the rows (alpha)."""
    d = torch.randn(c, n, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    rest = d[:, 1:].pow(2).sum()
    d[:, 0] *= torch.sqrt(share * rest / (c - share)) / d[:, 0].norm()
    assert (d[:, 0].pow(2).sum() / (d.pow(2).sum() / c)).item() == pytest.approx(share)
    return d


def test_tight_frame_existence_is_decided_at_the_boundary():
    with pytest.raises(ValueError, match="no tight frame"):
        x3.nearest_tight_frame_keeping_norms(_with_largest_share(1.01), iters=1, tol=1e-8)
    _, rec = x3.nearest_tight_frame_keeping_norms(_with_largest_share(0.95), iters=1, tol=1e-8)   # admissible
    assert rec["max_squared_norm_over_alpha"] == pytest.approx(0.95)


def test_tight_frame_refuses_a_zero_column():
    d = _unequal()
    d[:, 3] = 0.0
    with pytest.raises(ValueError, match="zero"):
        x3.nearest_tight_frame_keeping_norms(d, iters=10, tol=1e-8)


def test_tight_frame_reports_non_convergence():
    _, rec = x3.nearest_tight_frame_keeping_norms(_unequal(), iters=1, tol=1e-14)
    assert not rec["converged"]
    assert rec["iterations"] == 1


def test_mean_squared_cosine_and_its_welch_bound():
    eye = torch.eye(4, dtype=torch.float64)
    assert x3.mean_squared_cosine(eye) == 0.0
    assert x3.mean_squared_cosine(torch.cat([eye[:, :1], 3.0 * eye[:, :1]], dim=1)) == pytest.approx(1.0)
    q, _ = torch.linalg.qr(torch.randn(8, 8, generator=torch.Generator().manual_seed(3), dtype=torch.float64))
    entf = torch.cat([torch.eye(8, dtype=torch.float64), q], dim=1)                # an equal-norm tight frame
    assert x3.mean_squared_cosine(entf) == pytest.approx(x3.welch_bound(8, 16))    # which attains the bound
    assert x3.mean_squared_cosine(7.0 * entf) == pytest.approx(x3.welch_bound(8, 16))
    assert x3.welch_bound(8, 16) == pytest.approx((16 - 8) / (8 * 15))
    assert x3.mean_squared_cosine(_unequal()) > x3.welch_bound(16, 64)


def test_drop_columns_is_seeded_and_drops_a_quarter():
    kept, dropped = x3.drop_columns(2000, 0.25, seed=2026120501)
    again, _ = x3.drop_columns(2000, 0.25, seed=2026120501)
    other, _ = x3.drop_columns(2000, 0.25, seed=2026120502)
    assert len(dropped) == math.floor(0.25 * 2000) and len(kept) == 1500
    assert torch.equal(kept, again) and not torch.equal(kept, other)
    assert torch.equal(torch.sort(torch.cat([kept, dropped])).values, torch.arange(2000))
    assert torch.equal(kept, torch.sort(kept).values)
    with pytest.raises(ValueError):
        x3.drop_columns(10, 1.0, seed=1)


# --- synthesis -------------------------------------------------------------------

def test_synthesize_matches_a_rowwise_product_in_the_activation_layout():
    sae = _sae()
    acts = _acts()
    w, b = sae.encoder.weight.detach(), sae.encoder.bias.detach()
    cols = torch.tensor([0, 2, 5, 9, 17])
    d_prime = torch.randn(8, 5, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    out = x3.synthesize(acts, w, b, cols, d_prime, chunk=2)
    assert out.shape == acts.shape and out.dtype == torch.float32
    n, _, p = acts.shape
    for i in range(n):
        for j in range(p):
            z = torch.relu(w @ acts[i, :, j] + b)[cols]
            assert torch.allclose(out[i, :, j], d_prime.float() @ z, atol=1e-5)


def test_reconstruction_on_firing_columns_equals_the_full_reconstruction():
    sae = _sae(dead=(1, 4))
    acts = _acts()
    w, b = sae.encoder.weight.detach(), sae.encoder.bias.detach()
    d = x3.dictionary(sae.state_dict())
    cols = x3.firing_columns(acts, w, b)
    full = x3.synthesize(acts, w, b, torch.arange(24), d)
    live = x3.synthesize(acts, w, b, cols, d[:, cols])
    _, recon = sae(count.to_rows(acts))
    assert torch.allclose(full, live, atol=1e-6)          # dead atoms contribute exact zeros; BLAS order may differ
    assert torch.allclose(count.to_rows(full), recon.detach(), atol=1e-5)


def test_doubled_dictionary_doubles_the_activations_exactly():
    sae = _sae()
    acts = _acts()
    w, b = sae.encoder.weight.detach(), sae.encoder.bias.detach()
    d = x3.dictionary(sae.state_dict())
    cols = torch.arange(24)
    assert torch.equal(x3.synthesize(acts, w, b, cols, x3.scaled(d, 2.0)), 2.0 * x3.synthesize(acts, w, b, cols, d))


def test_synthesize_checks_shapes():
    sae = _sae()
    w, b = sae.encoder.weight.detach(), sae.encoder.bias.detach()
    with pytest.raises(ValueError):
        x3.synthesize(_acts(), w, b, torch.arange(5), torch.randn(8, 6, dtype=torch.float64))


def test_norm_step_gives_each_column_its_target_norm():
    y = torch.tensor([[3.0, 0.0, 1.0], [4.0, 0.0, 0.0]], dtype=torch.float64)
    target = torch.tensor([2.0, 0.5, 7.0], dtype=torch.float64)
    out = x3._with_norms(y, target)
    assert torch.allclose(out.norm(dim=0), target)                            # a zero column gets its norm too
    assert torch.allclose(out[:, 0], torch.tensor([1.2, 1.6], dtype=torch.float64))
    assert torch.equal(y[:, 1], torch.zeros(2, dtype=torch.float64))          # the input is not changed


def test_synthesize_rejects_activations_that_do_not_match_the_encoder():
    sae = _sae()
    w, b = sae.encoder.weight.detach(), sae.encoder.bias.detach()
    with pytest.raises(ValueError, match="activations"):
        x3.synthesize(torch.randn(5, 7, 3), w, b, torch.arange(5), torch.randn(8, 5, dtype=torch.float64))


def test_tight_frame_is_not_converged_unless_tight():
    _, rec = x3.nearest_tight_frame_keeping_norms(_unequal(), iters=5000, tol=1e-10, tightness=0.0)
    assert not rec["converged"] and rec["tightness_tolerance"] == 0.0
