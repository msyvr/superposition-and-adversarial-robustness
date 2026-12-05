"""X3: synthetic activations of known geometry with real activation statistics (week 7 B1, B2).

Lives at src/iuha/x3.py. From the proposal's X3 and week 7's B1 and B2:

  Source     An l1 autoencoder with count.py's settings, fit to layer4.1 activations of one epsilon = 0 model of
             set (b). Its codes z = relu(W x + b) carry the network's feature frequencies and magnitudes; its
             dictionary D is the tied decoder, W transposed, [C, A], with columns of unequal norm.
  Sets       x' = D'z for three changed dictionaries, each a convention:
               D' = 2D                           scale changes, geometry does not;
               D' = nearest equal-norm frame     geometry changes, scale (total dictionary energy) does not;
               D' = D less a random 25 percent   features dropped (seed in config.toml).
             The baseline is x-hat = Dz (D' = D), the reconstruction every x' rebuilds.

Only atoms that fire on at least one row enter the constructions: an atom whose code is zero everywhere
contributes nothing to any x', and would otherwise bend the frame and dilute the drop.

The nearest equal-norm tight frame is found by alternating projection (Tropp, Dhillon, Heath and Strohmer, 2005,
"Designing structured tight frames via an alternating projection method"), started from D: the nearest
alpha-tight frame to Y is sqrt(alpha) U V^T from Y's thin SVD, and the nearest equal-norm matrix scales each
column to norm r. Here r^2 = ||D||_F^2 / A keeps the dictionary's energy, and alpha = A r^2 / C. The iteration
stops when successive iterates differ by less than `tol` (relative Frobenius norm); it reaches a nearby
equal-norm tight frame, not a certified nearest one, so the distance from D is recorded.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from iuha.measures.count import to_rows

VERSION = "x3.py 2026-12-05 v1"


# ---------------------------------------------------------------------------
# The source autoencoder's dictionary and codes
# ---------------------------------------------------------------------------
def dictionary(state: dict) -> torch.Tensor:
    """D = the tied decoder, encoder.weight transposed: [C, A], float64."""
    return state["encoder.weight"].detach().t().double().contiguous()


def encode_rows(rows: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """z = relu(W x + b) for rows [R, C], as count.TiedSAE.encode computes it."""
    return F.relu(F.linear(rows, weight, bias))


def firing_columns(acts: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, chunk: int = 500,
                   device: torch.device | None = None) -> torch.Tensor:
    """Indices (sorted, long) of the atoms whose code is positive on at least one image x position row."""
    device = device or torch.device("cpu")
    w, b = weight.to(device).float(), bias.to(device).float()
    fired = torch.zeros(w.shape[0], dtype=torch.bool, device=device)
    for i in range(0, acts.shape[0], chunk):
        z = encode_rows(to_rows(acts[i:i + chunk]).to(device).float(), w, b)
        fired |= (z > 0).any(dim=0)
    return torch.nonzero(fired.cpu()).flatten()


# ---------------------------------------------------------------------------
# The three changed dictionaries
# ---------------------------------------------------------------------------
def scaled(d: torch.Tensor, c: float) -> torch.Tensor:
    """D' = c D: scale changes, geometry does not."""
    if c <= 0:
        raise ValueError(f"the scale must be positive, got {c}")
    return d * c


def _equal_norm(y: torch.Tensor, r: float) -> torch.Tensor:
    """Each column scaled to norm r (a zero column becomes r times a coordinate vector)."""
    norms = y.norm(dim=0)
    out = y * (r / norms.clamp_min(torch.finfo(y.dtype).tiny))
    zero = norms == 0
    if zero.any():
        idx = torch.nonzero(zero).flatten()
        out[:, idx] = 0
        out[idx % y.shape[0], idx] = r
    return out


def _tight(y: torch.Tensor, alpha: float) -> torch.Tensor:
    """The nearest alpha-tight frame (Y Y^T = alpha I) to y: sqrt(alpha) times its polar factor U V^T."""
    u, _, vh = torch.linalg.svd(y, full_matrices=False)
    return math.sqrt(alpha) * (u @ vh)


def nearest_equal_norm_tight_frame(d: torch.Tensor, iters: int, tol: float, tightness: float = 1e-8):
    """Alternating projection from D to an equal-norm tight frame with D's energy. Returns (frame, record).

    Converged means both: successive iterates differ by less than `tol`, and the frame is tight, its Gram matrix
    within `tightness` of alpha I (relative Frobenius norm). A fixed point that is not tight does not count.
    """
    c, n = d.shape
    if n < c:
        raise ValueError(f"a tight frame needs at least as many columns as rows: {n} columns, {c} rows")
    d = d.double()
    r2 = float(d.pow(2).sum()) / n
    r, alpha = math.sqrt(r2), n * r2 / c
    y, change, k = d, math.inf, 0
    for k in range(1, iters + 1):
        nxt = _equal_norm(_tight(y, alpha), r)
        change = float((nxt - y).norm() / y.norm())
        y = nxt
        if change < tol:
            break
    return y, _frame_record(d, y, r2, alpha, k, change, tol, tightness)


def _frame_record(d, f, r2, alpha, iterations, change, tol, tightness) -> dict:
    c, n = d.shape
    gram = f @ f.t()
    target = alpha * torch.eye(c, dtype=f.dtype)
    welch = n * n * r2 * r2 / c                     # ||F^T F||_F^2 of an equal-norm tight frame
    tight_error = float((gram - target).norm() / target.norm())
    return {
        "rows": c, "columns": n, "column_norm": math.sqrt(r2), "alpha": alpha,
        "iterations": iterations, "last_change": change, "tol": tol, "tightness_tolerance": tightness,
        "converged": change < tol and tight_error < tightness, "tightness_error": tight_error,
        "frame_potential_over_welch": float((f.t() @ f).pow(2).sum()) / welch,
        "relative_distance": float((f - d).norm() / d.norm()),
        "energy_ratio": float(f.pow(2).sum() / d.pow(2).sum()),
    }


def drop_columns(n: int, frac: float, seed: int):
    """A random floor(frac n) of n columns dropped, by `seed`. Returns (kept, dropped), each sorted."""
    if not 0 < frac < 1:
        raise ValueError(f"the fraction dropped must lie in (0, 1), got {frac}")
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    k = math.floor(frac * n)
    return torch.sort(perm[k:]).values, torch.sort(perm[:k]).values


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------
def synthesize(acts: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, columns: torch.Tensor,
               d_prime: torch.Tensor, chunk: int = 500, device: torch.device | None = None) -> torch.Tensor:
    """x' = D' z[columns] for every image x position row, returned in the activations' layout [N, C, P], float32."""
    if acts.dim() != 3 or acts.shape[1] != weight.shape[1]:
        raise ValueError(f"activations {tuple(acts.shape)} do not match the encoder's {tuple(weight.shape)}")
    if d_prime.shape != (acts.shape[1], len(columns)):
        raise ValueError(f"D' must be [{acts.shape[1]}, {len(columns)}], got {tuple(d_prime.shape)}")
    device = device or torch.device("cpu")
    w, b = weight.to(device).float(), bias.to(device).float()
    dp, cols = d_prime.to(device).float(), columns.to(device)
    n, c, p = acts.shape
    out = torch.empty(n, c, p, dtype=torch.float32)
    for i in range(0, n, chunk):
        z = encode_rows(to_rows(acts[i:i + chunk]).to(device).float(), w, b)[:, cols]
        rows = z @ dp.t()                                               # [b*P, C]
        out[i:i + chunk] = rows.reshape(-1, p, c).permute(0, 2, 1).cpu()
    return out
