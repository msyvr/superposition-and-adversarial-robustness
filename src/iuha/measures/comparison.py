"""The comparison statistic for the count: an effective count that needs no autoencoder.

Lives at src/iuha/measures/comparison.py. Definition: docs/prereg.md, "Comparison statistic" (copied from the final
proposal's Methods), added after the count's toy validation (P3) failed.

Definition
----------
With M = (1/N) sum x x^T the uncentered second-moment matrix of the activations over the image x position rows the
count's activity is summed over, and u_1, ..., u_d its eigenvectors: the totals a_k+ = sum max(u_k^T x, 0) and
a_k- = sum max(-u_k^T x, 0) over those rows, their shares s among the 2d totals, and exp(-sum s log s), in each
input condition. M = Sigma + mu mu^T includes the activations' mean mu.

Choices the definition leaves open (recorded here and in every result)
-----------------------------------------------------------------------
Rows       All image x position rows of the activations passed in ([images, channels, positions]), as
           count.atom_totals sums over; N is their number.
Conditions count.apply_condition itself: raw, global rescale (to a reference norm), standardize.
Entropy    0 log 0 = 0; no smoothing (the definition states exp(-sum s log s); the count's 1e-10 smoothing comes
           from Bereska et al.'s code for the count, not from this definition).
Precision  M, its eigenvectors (torch.linalg.eigh) and the totals in float64.
Signs      An eigenvector's sign is arbitrary; flipping it swaps a_k+ and a_k-, which leaves the shares' multiset
           and so the statistic unchanged.
Ties       With exactly equal eigenvalues the eigenvectors are not unique and neither is the statistic; real
           activations do not produce exact ties, and the smallest eigenvalue gap is recorded.
Inputs     Clean and adversarial activations are measured separately; the model's value is their mean, as the
           count's (at epsilon = 0 the adversarial inputs equal the clean ones).

Properties: the statistic does not change under the global rescale (scaling x scales every total alike) or under
any rotation of the channel axis; it lies between 1 and 2d.
"""
from __future__ import annotations

import math

import torch

from iuha.measures.count import CONDITIONS, apply_condition, to_rows

VERSION = "comparison.py 2026-11-03 v1"


def _check(acts: torch.Tensor) -> None:
    if acts.dim() != 3:
        raise ValueError(f"activations must be [images, channels, positions], got {tuple(acts.shape)}")


@torch.no_grad()
def second_moment(acts: torch.Tensor, chunk: int = 500) -> tuple[torch.Tensor, int]:
    """M = (1/N) sum over all image x position rows of x x^T, float64 [channels, channels]; and N."""
    _check(acts)
    c = acts.shape[1]
    m = torch.zeros(c, c, dtype=torch.float64)
    n = 0
    for i in range(0, acts.shape[0], chunk):
        x = to_rows(acts[i:i + chunk]).double()             # [b * P, C]
        m += x.T @ x
        n += x.shape[0]
    return m / n, n


@torch.no_grad()
def half_direction_totals(acts: torch.Tensor, basis: torch.Tensor, chunk: int = 500):
    """(a_+, a_-): per column u_k of `basis`, sum over all rows of max(u_k^T x, 0) and of max(-u_k^T x, 0)."""
    _check(acts)
    basis = basis.double()
    pos = torch.zeros(basis.shape[1], dtype=torch.float64)
    neg = torch.zeros(basis.shape[1], dtype=torch.float64)
    for i in range(0, acts.shape[0], chunk):
        proj = to_rows(acts[i:i + chunk]).double() @ basis  # [b * P, d]
        pos += proj.clamp(min=0).sum(dim=0)
        neg += (-proj).clamp(min=0).sum(dim=0)
    return pos, neg


def statistic_from_totals(totals: torch.Tensor) -> tuple[float, float, int]:
    """exp(-sum s log s) over the shares s of `totals` (0 log 0 = 0). Returns (statistic, entropy, nonzero)."""
    totals = totals.double()
    if (totals < 0).any():
        raise ValueError("totals must be non-negative")
    total = totals.sum()
    if total <= 0:
        return float("nan"), float("nan"), 0
    s = totals[totals > 0] / total
    h = float(-(s * s.log()).sum())
    return math.exp(h), h, int(s.numel())


@torch.no_grad()
def comparison_statistic(acts: torch.Tensor, condition: str = "raw", reference_norm: float | None = None,
                         chunk: int = 500) -> dict:
    """The comparison statistic of one set of activations [images, channels, positions] in one condition."""
    _check(acts)
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    x, info = apply_condition(acts, condition, reference_norm)
    m, n = second_moment(x, chunk)
    eigenvalues, eigenvectors = torch.linalg.eigh(m)        # ascending; columns are u_k
    pos, neg = half_direction_totals(x, eigenvectors, chunk)
    value, entropy, nonzero = statistic_from_totals(torch.cat([pos, neg]))
    gaps = eigenvalues.diff()
    return {
        "statistic": value, "entropy": entropy, "half_directions": 2 * acts.shape[1],
        "half_directions_nonzero": nonzero, "rows": n,
        "images": acts.shape[0], "channels": acts.shape[1], "positions": acts.shape[2],
        "eigenvalue_min": float(eigenvalues[0]), "eigenvalue_max": float(eigenvalues[-1]),
        "smallest_eigenvalue_gap": float(gaps.min()) if gaps.numel() else float("nan"),
        "transform": info, "version": VERSION,
    }


def model_comparison(clean: torch.Tensor, condition: str = "raw", adversarial: torch.Tensor | None = None,
                     epsilon: float = 0.0, reference_norm: float | None = None,
                     adversarial_reference_norm: float | None = None, chunk: int = 500) -> dict:
    """Clean and adversarial values for one model and condition; the model's value is their mean.

    At epsilon = 0 the adversarial inputs equal the clean ones, so the clean value is used for both. The global
    rescale takes a reference norm for each input (C1: separately for clean and adversarial inputs); the
    adversarial one defaults to the clean one.
    """
    c = comparison_statistic(clean, condition, reference_norm, chunk)
    if epsilon == 0:
        a = c
    else:
        if adversarial is None:
            raise ValueError("epsilon > 0 needs the adversarial activations")
        adv_ref = adversarial_reference_norm if adversarial_reference_norm is not None else reference_norm
        a = comparison_statistic(adversarial, condition, adv_ref, chunk)
    return {
        "statistic": (c["statistic"] + a["statistic"]) / 2,
        "clean": c, "adversarial": a, "adversarial_equals_clean": epsilon == 0,
        "condition": condition, "epsilon": epsilon, "version": VERSION,
    }
