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
    return d * torch.linspace(0.2, 3.0, n, dtype=torch.float64)       # columns of unequal norm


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


def test_tight_frame_is_equal_norm_tight_and_keeps_energy():
    d = _unequal()
    f, rec = x3.nearest_equal_norm_tight_frame(d, iters=5000, tol=1e-10)
    c, n = d.shape
    r2 = d.pow(2).sum() / n
    alpha = n * r2 / c
    assert rec["converged"]
    assert torch.allclose(f.pow(2).sum(0), r2.expand(n), rtol=1e-12)              # equal norms, exactly
    assert torch.allclose(f @ f.t(), alpha * torch.eye(c, dtype=f.dtype), atol=1e-6 * alpha)
    assert f.pow(2).sum().item() == pytest.approx(d.pow(2).sum().item(), rel=1e-12)
    assert rec["tightness_error"] < 1e-6
    assert rec["frame_potential_over_welch"] == pytest.approx(1.0, abs=1e-6)


def test_tight_frame_lands_near_its_start():
    d = _unequal()
    f, rec = x3.nearest_equal_norm_tight_frame(d, iters=5000, tol=1e-10)
    other, _ = x3.nearest_equal_norm_tight_frame(_unequal(seed=99), iters=5000, tol=1e-10)
    other = other * (f.norm() / other.norm())
    assert (f - d).norm() < (other - d).norm()
    assert rec["relative_distance"] == pytest.approx(((f - d).norm() / d.norm()).item())


def test_tight_frame_fixes_an_equal_norm_tight_frame():
    q, _ = torch.linalg.qr(torch.randn(8, 8, generator=torch.Generator().manual_seed(3), dtype=torch.float64))
    entf = 1.5 * torch.cat([torch.eye(8, dtype=torch.float64), q], dim=1)        # two orthonormal bases
    f, rec = x3.nearest_equal_norm_tight_frame(entf, iters=100, tol=1e-12)
    assert torch.allclose(f, entf, atol=1e-10)
    assert rec["iterations"] <= 2


def test_tight_frame_needs_at_least_as_many_columns_as_rows():
    with pytest.raises(ValueError, match="columns"):
        x3.nearest_equal_norm_tight_frame(torch.randn(8, 4, dtype=torch.float64), iters=10, tol=1e-8)


def test_tight_frame_reports_non_convergence():
    _, rec = x3.nearest_equal_norm_tight_frame(_unequal(), iters=1, tol=1e-14)
    assert not rec["converged"]
    assert rec["iterations"] == 1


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


def test_equal_norm_step_gives_a_zero_column_the_common_norm():
    y = torch.tensor([[3.0, 0.0, 1.0], [4.0, 0.0, 0.0]], dtype=torch.float64)
    out = x3._equal_norm(y, 2.0)
    assert torch.allclose(out.norm(dim=0), torch.full((3,), 2.0, dtype=torch.float64))
    assert torch.equal(y[:, 1], torch.zeros(2, dtype=torch.float64))          # the input is not changed


def test_synthesize_rejects_activations_that_do_not_match_the_encoder():
    sae = _sae()
    w, b = sae.encoder.weight.detach(), sae.encoder.bias.detach()
    with pytest.raises(ValueError, match="activations"):
        x3.synthesize(torch.randn(5, 7, 3), w, b, torch.arange(5), torch.randn(8, 5, dtype=torch.float64))


def test_tight_frame_is_not_converged_unless_tight():
    _, rec = x3.nearest_equal_norm_tight_frame(_unequal(), iters=5000, tol=1e-10, tightness=0.0)
    assert not rec["converged"] and rec["tightness_tolerance"] == 0.0
