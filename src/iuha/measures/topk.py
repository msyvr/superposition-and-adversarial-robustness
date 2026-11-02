"""The normalized TopK error (Gorton and Lewis 2025, Section 4 and Appendix B), one implementation for every task.

Lives at src/iuha/measures/topk.py beside count.py, so set (a), set (b), set (c), P5 and the constructed cases call the
same code. Written by team iuha (week 3, task B3, from week 2's D2); docs/prereg.md, "The normalized TopK error",
registers the formula.

Contract
--------
Input
    Activations as a tensor [images, channels, positions], as count.py takes them (count.from_conv turns a conv
    stage [N, C, H, W] into [N, C, H*W]). Every image x position row is a vector to reconstruct.
Conditions
    count.apply_condition's transforms, so both measures see identical inputs: per-channel standardized (the
    authors' condition, P) and the global rescale to a reference mean norm (G). Raw is accepted for the constructed
    cases.
Autoencoder
    x_hat = W_dec · TopK_k(W_enc (x - b_pre) + b_enc) + b_pre, with b_pre initialized to the per-channel mean of the
    training rows. Expansion 8 (latents = 8 x channels), batch 4096, Adam at 5e-4, until the mean training loss
    changes by less than 1 percent between epochs, at most 50 epochs; k in {8, 16, 32}, 16 primary.
    Not stated by the registration, so taken from Gao et al. (2024)'s TopK autoencoder: TopK keeps the k largest
    pre-activations and passes them through a ReLU, so at most k latents are active and none is negative; W_dec's
    columns start as random unit vectors and W_enc starts as W_dec's transpose; b_enc starts at zero; the loss is
    the mean squared error, with no auxiliary loss for dead latents and no constraint on W_dec's norms.
Rows
    Trained and scored on every row: clean inputs, all positions of the 10,000 images.
Error
    sum ||x - x_hat||^2 / sum ||x - x_bar||^2 over the same rows, x_bar their per-channel mean: the fraction of
    variance unexplained, which a global rescale cannot change and which puts centered (standardized) and uncentered
    inputs on one footing, since b_pre reconstructs the mean at no cost.
Seeds
    The seed seeds torch: initialization and the order of rows in each epoch. Two seeds per model, averaged
    (config.toml [seeds].autoencoder's s1 and s2, as for the count).
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .count import _check, apply_condition, to_rows

VERSION = "topk.py 2026-11-01 v1"
K_VALUES = (8, 16, 32)
PRIMARY_K = 16
CONDITIONS = ("standardize", "rescale")  # the registered ones; count.apply_condition also takes "raw"

__all__ = ["CONDITIONS", "K_VALUES", "PRIMARY_K", "TopKConfig", "TopKSAE", "fit_topk", "fraction_unexplained",
           "measure_topk", "model_topk", "reconstruction_error", "to_rows"]


@dataclass(frozen=True)
class TopKConfig:
    """Training settings. Defaults are the registration's."""
    expansion: int = 8
    batch_size: int = 4096
    learning_rate: float = 5e-4
    max_epochs: int = 50
    tolerance: float = 0.01  # stop once the epoch's mean loss changes by less than this, relative


class TopKSAE(nn.Module):
    def __init__(self, input_dim: int, n_latents: int, k: int, b_pre: torch.Tensor):
        super().__init__()
        if not 1 <= k <= n_latents:
            raise ValueError(f"k must be between 1 and the {n_latents} latents, got {k}")
        self.input_dim, self.n_latents, self.k = input_dim, n_latents, k
        w_dec = torch.randn(input_dim, n_latents)
        w_dec = w_dec / w_dec.norm(dim=0, keepdim=True)
        self.w_dec = nn.Parameter(w_dec)
        self.w_enc = nn.Parameter(w_dec.t().clone())
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.b_pre = nn.Parameter(b_pre.detach().clone().float())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = (x - self.b_pre) @ self.w_enc.t() + self.b_enc
        kept = pre.topk(self.k, dim=1)
        return torch.zeros_like(pre).scatter(1, kept.indices, F.relu(kept.values))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x) @ self.w_dec.t() + self.b_pre


def fraction_unexplained(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    """sum ||x - x_hat||^2 / sum ||x - x_bar||^2 over the rows of x [rows, channels], x_bar their per-channel mean."""
    x, x_hat = x.double(), x_hat.double()
    total = ((x - x.mean(dim=0)) ** 2).sum().item()
    if not total > 0:
        raise ValueError("the rows have no variance to explain")
    return ((x - x_hat) ** 2).sum().item() / total


@torch.no_grad()
def reconstruction_error(sae: TopKSAE, rows: torch.Tensor, device: torch.device, chunk: int = 8192) -> float:
    """fraction_unexplained over every row, summed in chunks so a stage's rows need not pass through at once."""
    mean = rows.double().mean(dim=0)
    residual = total = 0.0
    sae.eval()
    for i in range(0, rows.shape[0], chunk):
        x = rows[i:i + chunk].to(device).float()
        residual += ((x.double() - sae(x).double()) ** 2).sum().item()
        total += ((x.double() - mean.to(device)) ** 2).sum().item()
    if not total > 0:
        raise ValueError("the rows have no variance to explain")
    return residual / total


def fit_topk(rows: torch.Tensor, k: int, seed: int, cfg: TopKConfig | None = None,
             device: torch.device | None = None, log: Callable = print):
    """Train one TopK autoencoder on rows [rows, channels]. Returns (the trained autoencoder, a record)."""
    cfg = cfg or TopKConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    torch.manual_seed(seed)  # initialization and each epoch's order
    x_all = rows.to(device).float()
    b_pre = x_all.mean(dim=0)
    sae = TopKSAE(x_all.shape[1], int(cfg.expansion * x_all.shape[1]), k, b_pre).to(device)
    optimizer = torch.optim.Adam(sae.parameters(), lr=cfg.learning_rate)
    n = x_all.shape[0]

    losses, stopped_early = [], False
    for _ in range(cfg.max_epochs):
        sae.train()
        order = torch.randperm(n).to(device)
        squared, count = 0.0, 0
        for i in range(0, n, cfg.batch_size):
            x = x_all[order[i:i + cfg.batch_size]]
            loss = F.mse_loss(sae(x), x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            squared += loss.item() * x.numel()
            count += x.numel()
        losses.append(squared / count)
        if len(losses) > 1 and abs(losses[-1] / losses[-2] - 1) < cfg.tolerance:
            stopped_early = True
            break
    record = {
        "k": k, "seed": seed, "n_latents": sae.n_latents, "rows": n, "epochs_run": len(losses),
        "stopped_early": stopped_early, "epoch_losses": losses, "b_pre_initial": b_pre.cpu().tolist(),
        "seconds": time.perf_counter() - t0,
    }
    log(f"\tk {k}, seed {seed}: {len(losses)} epochs ({'stopped' if stopped_early else 'at the limit'}), "
        f"final loss {losses[-1]:.6g}")
    return sae, record


def _fit_and_score(rows, k, seed, cfg, device, log):
    sae, fit = fit_topk(rows, k, seed, cfg, device, log)
    error = reconstruction_error(sae, rows, device)
    return {"k": k, "seed": seed, "error": error, "fit": {key: v for key, v in fit.items() if key != "b_pre_initial"}}


def measure_topk(acts: torch.Tensor, seed: int, k: int = PRIMARY_K, condition: str = "standardize",
                 reference_norm: float | None = None, cfg: TopKConfig | None = None,
                 device: torch.device | None = None, log: Callable = print) -> dict:
    """One fit: transform by condition, train on every row at this k and seed, and score every row."""
    _check(acts)
    cfg = cfg or TopKConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, info = apply_condition(acts, condition, reference_norm)
    rows = to_rows(x)
    return {"condition": condition, "rows": rows.shape[0], "transform": info, "config": asdict(cfg),
            "version": VERSION, **_fit_and_score(rows, k, seed, cfg, device, log)}


def model_topk(acts: torch.Tensor, seeds: Sequence[int], ks: Sequence[int] = K_VALUES,
               condition: str = "standardize", reference_norm: float | None = None,
               cfg: TopKConfig | None = None, device: torch.device | None = None, log: Callable = print) -> dict:
    """Every k at every seed for one model and condition, the condition applied once. The model's error at each k
    is the mean over the seeds; every fit is recorded."""
    _check(acts)
    cfg = cfg or TopKConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, info = apply_condition(acts, condition, reference_norm)
    rows = to_rows(x)
    fits = [_fit_and_score(rows, k, seed, cfg, device, log) for k in ks for seed in seeds]
    error = {k: sum(f["error"] for f in fits if f["k"] == k) / len(seeds) for k in ks}
    return {"condition": condition, "rows": rows.shape[0], "transform": info, "config": asdict(cfg),
            "version": VERSION, "seeds": list(seeds), "error": error, "fits": fits}
