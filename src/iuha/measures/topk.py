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
    training rows. Expansion 8 (latents = 8 x channels), batch 4096, Adam at 5e-4, all 50 epochs; k in {8, 16, 32},
    16 primary. The registered 1 percent rule stopped too early (docs/prereg.md, November 5, 2026), so each fit
    records the epoch at which it would have stopped and it stops none; stop_early=True restores it.
    Gorton and Lewis's Appendix B where it states a setting, Gao et al. (2024) where it is silent (Monica's review of
    PR #22):
    - the k largest pre-activations pass through a ReLU, so at most k latents are active and none is negative;
      W_dec's columns start as random unit vectors and W_enc as W_dec's transpose; b_enc starts at zero.
    - Unit-norm decoder (Gao et al.'s released code, train.py at 4965b94, lines 585-586): after every backward pass
      W_dec's columns are set back to unit norm and each column's gradient component along it is removed.
    - Loss: the squared error scaled by the rows' variance (Gao et al.'s mse_scale), so it is the fraction of
      variance unexplained and the auxiliary weight means the same at every activation scale; plus AuxK.
    - AuxK (Appendix B: "top-k_aux was 512 and the auxiliary loss weight was 1", capped at the dictionary size): the
      aux_k largest pre-activations of the dead latents, through a ReLU, reconstruct the main residual e = x - x_hat;
      the term is sum ||e - e_hat||^2 / sum ||e - e_bar||^2 over the batch, Gao et al.'s normalized_mse. Its value
      is their code's: b_pre, which their code adds to both sides of the term, cancels. The one difference is that
      their code then gives b_pre a gradient through the reconstruction side, which this term does not (b_pre still
      gets AuxK's gradient through the encoder's input, x - b_pre, as in theirs).
    - Dead: a latent that fired (was positive) on no training row in the previous epoch, so AuxK starts at epoch 2
      (Monica's window: an average latent fires rows x k / latents times an epoch, ~625 at set (b)'s deepest stage).
      One that fires again leaves the dead set at once, as in Gao et al.'s code, so AuxK never counts a latent the
      main TopK uses.
    The stopping rule reads the reconstruction term; the auxiliary term, which starts at epoch 2, is recorded beside
    it. Each fit records its dead latents per epoch and after training.
Rows
    Trained and scored on every row: clean inputs, all positions of the 10,000 images.
Error
    sum ||x - x_hat||^2 / sum ||x - x_bar||^2 over the same rows, x_bar their per-channel mean: the fraction of
    variance unexplained, which a global rescale cannot change and which puts centered (standardized) and uncentered
    inputs on one footing, since b_pre reconstructs the mean at no cost. Summed in float64 on the CPU, a chunk at a
    time. A loss or an error that is not finite raises; it is never averaged in.
Seeds
    The seed seeds torch: initialization and the order of rows in each epoch. Two seeds per model, averaged
    (config.toml [seeds].autoencoder's s1 and s2, as for the count).
Memory
    The rows are the condition's output reshaped, one float32 copy of the activations; the transformed activations
    are released once the rows exist. count.apply_condition holds a float64 copy of one chunk of images at a time.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .count import _check, apply_condition, to_rows

VERSION = "topk.py 2026-11-03 v2"
K_VALUES = (8, 16, 32)
PRIMARY_K = 16
CONDITIONS = ("standardize", "rescale")  # the registered ones; count.apply_condition also takes "raw"
CHUNK = 8192

__all__ = ["CONDITIONS", "K_VALUES", "PRIMARY_K", "TopKConfig", "TopKSAE", "auxiliary_loss", "fit_topk",
           "fraction_unexplained", "measure_topk", "model_topk", "reconstruction_error", "score", "stopping_epoch",
           "to_rows", "unit_norm_decoder_"]


@dataclass(frozen=True)
class TopKConfig:
    """Training settings. Defaults are the registration's and Gorton and Lewis's Appendix B's."""
    expansion: int = 8
    batch_size: int = 4096
    learning_rate: float = 5e-4
    max_epochs: int = 50
    tolerance: float = 0.01  # the rule: the epoch's mean reconstruction loss changes by less than this, relative
    aux_k: int = 512  # Appendix B's top-k_aux; a fit caps it at its dictionary size
    aux_coefficient: float = 1.0  # Appendix B's auxiliary-loss weight; 0 turns AuxK off
    stop_early: bool = False  # docs/prereg.md, November 5, 2026: every epoch runs; the rule's epoch is recorded

    def __post_init__(self) -> None:
        if not (self.expansion >= 1 and self.batch_size >= 1 and self.max_epochs >= 1 and self.aux_k >= 1):
            raise ValueError(f"expansion, batch_size, max_epochs and aux_k must be at least 1: {self}")
        if not (self.learning_rate >= 0 and self.aux_coefficient >= 0):
            raise ValueError(f"learning_rate and aux_coefficient must be non-negative: {self}")
        if not 0 < self.tolerance < 1:
            raise ValueError(f"tolerance must be in (0, 1), got {self.tolerance}")


def _top(pre: torch.Tensor, k: int) -> torch.Tensor:
    """The k largest of each row through a ReLU, every other entry zero."""
    kept = pre.topk(k, dim=1)
    return torch.zeros_like(pre).scatter(1, kept.indices, F.relu(kept.values))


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

    def pre_activations(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.b_pre) @ self.w_enc.t() + self.b_enc

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return _top(self.pre_activations(x), self.k)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.w_dec.t() + self.b_pre

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


def auxiliary_loss(sae: TopKSAE, x: torch.Tensor, x_hat: torch.Tensor, pre: torch.Tensor, dead: torch.Tensor,
                   aux_k: int) -> torch.Tensor:
    """Gao et al.'s AuxK on one batch: the aux_k largest pre-activations of the dead latents, through a ReLU,
    reconstruct the residual e = x - x_hat (held fixed); sum ||e - e_hat||^2 / sum ||e - e_bar||^2. Live latents'
    pre-activations are zeroed first, as Gao et al.'s mask does, so only a dead latent with a positive pre-activation
    contributes. A residual with no variance gives 0 (their nan_to_num(0) gives 0 only when the squared error is 0
    too), so a batch of one row adds nothing; their loader drops a last partial batch, and this one trains on it."""
    e = (x - x_hat).detach()
    e_hat = _top(pre * dead.to(pre.dtype), aux_k) @ sae.w_dec.t()
    total = ((e - e.mean(dim=0)) ** 2).sum()
    loss = ((e - e_hat) ** 2).sum() / total.clamp_min(torch.finfo(total.dtype).tiny)
    return torch.where(total > 0, loss, torch.zeros_like(loss))


@torch.no_grad()
def unit_norm_decoder_(sae: TopKSAE) -> None:
    """Gao et al.'s step after every backward pass (train.py at 4965b94, lines 585-586): W_dec's columns back to unit
    norm, then each column's gradient component along that column removed."""
    w = sae.w_dec
    w.div_(w.norm(dim=0, keepdim=True))
    if w.grad is not None:
        w.grad.sub_((w * w.grad).sum(dim=0, keepdim=True) * w)


def stopping_epoch(losses: Sequence[float], tolerance: float) -> int | None:
    """The first epoch (counting from 1) at which the rule stops: its loss changed by less than tolerance, relative,
    from the epoch before. None if no epoch does."""
    for epoch in range(1, len(losses)):
        change = abs(losses[epoch] - losses[epoch - 1])
        if change == 0 or (losses[epoch - 1] != 0 and change / abs(losses[epoch - 1]) < tolerance):
            return epoch + 1
    return None


def _ratio(residual: float, total: float) -> float:
    if not (math.isfinite(residual) and math.isfinite(total)):
        raise ValueError(f"the error is not finite: residual {residual}, total {total}")
    if not total > 0:
        raise ValueError("the rows have no variance to explain")
    return residual / total


def fraction_unexplained(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    """sum ||x - x_hat||^2 / sum ||x - x_bar||^2 over the rows of x [rows, channels], x_bar their per-channel mean."""
    x, x_hat = x.double(), x_hat.double()
    return _ratio(((x - x_hat) ** 2).sum().item(), ((x - x.mean(dim=0)) ** 2).sum().item())


def _row_mean(rows: torch.Tensor, chunk: int = CHUNK) -> torch.Tensor:
    """The per-channel mean in float64, without a float64 copy of every row."""
    total = torch.zeros(rows.shape[1], dtype=torch.float64)
    for i in range(0, rows.shape[0], chunk):
        total += rows[i:i + chunk].cpu().sum(dim=0, dtype=torch.float64)
    return total / rows.shape[0]


@torch.no_grad()
def score(sae: TopKSAE, rows: torch.Tensor, device: torch.device, chunk: int = CHUNK) -> dict:
    """The error over every row, and the latents that fire on none, a chunk at a time; sums in float64 on the CPU."""
    mean = _row_mean(rows, chunk)
    residual = total = 0.0
    fired = torch.zeros(sae.n_latents, dtype=torch.bool)
    sae.eval()
    for i in range(0, rows.shape[0], chunk):
        x = rows[i:i + chunk].to(device).float()
        z = sae.encode(x)
        x_hat = sae.decode(z).cpu().double()
        x = x.cpu().double()
        residual += ((x - x_hat) ** 2).sum().item()
        total += ((x - mean) ** 2).sum().item()
        fired |= (z > 0).any(dim=0).cpu()
    return {"error": _ratio(residual, total), "dead_latents": int((~fired).sum().item())}


def reconstruction_error(sae: TopKSAE, rows: torch.Tensor, device: torch.device, chunk: int = CHUNK) -> float:
    return score(sae, rows, device, chunk)["error"]


def _row_variance(rows: torch.Tensor, mean: torch.Tensor, chunk: int = CHUNK) -> float:
    """The mean over rows and channels of (x - x_bar)^2, in float64 a chunk at a time: Gao et al.'s 1 / mse_scale."""
    total = 0.0
    for i in range(0, rows.shape[0], chunk):
        total += ((rows[i:i + chunk].cpu().double() - mean) ** 2).sum().item()
    variance = total / rows.numel()
    if not (math.isfinite(variance) and variance > 0):
        raise ValueError(f"the rows' variance must be finite and positive, got {variance}")
    return variance


def _epoch(sae: TopKSAE, optimizer, x_all: torch.Tensor, cfg: TopKConfig, dead: torch.Tensor, aux_k: int,
           mse_scale: float) -> tuple[float, float, torch.Tensor]:
    """One pass over the rows in a fresh order. Returns the mean reconstruction and auxiliary losses, and which
    latents fired on some row. AuxK runs only when some latent is dead. A dead latent that fires, in this batch or an
    earlier one of the epoch, leaves the dead set at once, as in Gao et al.'s code, which updates its firing record
    before the mask: AuxK never counts a latent the main TopK already uses."""
    sae.train()
    n = x_all.shape[0]
    order = torch.randperm(n).to(x_all.device)
    sums = torch.zeros(2, dtype=torch.float64, device="cpu" if x_all.device.type == "mps" else x_all.device)
    fired = torch.zeros_like(dead)
    use_aux = cfg.aux_coefficient > 0 and bool(dead.any())
    for i in range(0, n, cfg.batch_size):
        x = x_all[order[i:i + cfg.batch_size]]
        pre = sae.pre_activations(x)
        z = _top(pre, sae.k)
        x_hat = sae.decode(z)
        fired |= (z.detach() > 0).any(dim=0)
        recon = F.mse_loss(x_hat, x) * mse_scale
        aux = (auxiliary_loss(sae, x, x_hat, pre, dead & ~fired, aux_k) if use_aux else torch.zeros_like(recon))
        optimizer.zero_grad()
        (recon + cfg.aux_coefficient * aux).backward()
        unit_norm_decoder_(sae)
        optimizer.step()
        # move, then cast: on MPS, .to("cpu", torch.float64) in one call returns zeros
        sums += torch.stack([recon.detach(), aux.detach()]).to(sums.device).double() * x.shape[0]
    recon_mean, aux_mean = (sums / n).tolist()  # one sync per epoch, not per step
    return recon_mean, aux_mean, fired


def fit_topk(rows: torch.Tensor, k: int, seed: int, cfg: TopKConfig | None = None,
             device: torch.device | None = None, log: Callable = print, track_error: bool = False):
    """Train one TopK autoencoder on rows [rows, channels]. Returns (the trained autoencoder, a record). A loss that
    is not finite raises. track_error scores every row after every epoch (the stopping check)."""
    cfg = cfg or TopKConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    torch.manual_seed(seed)  # initialization and each epoch's order
    x_all = rows.to(device).float()
    mean = _row_mean(rows)
    mse_scale = 1 / _row_variance(rows, mean)
    sae = TopKSAE(x_all.shape[1], int(cfg.expansion * x_all.shape[1]), k, mean.float()).to(device)
    optimizer = torch.optim.Adam(sae.parameters(), lr=cfg.learning_rate)
    aux_k = min(cfg.aux_k, sae.n_latents)
    dead = torch.zeros(sae.n_latents, dtype=torch.bool, device=device)  # nothing is dead before the first epoch

    history = {"epoch_losses": [], "epoch_aux_losses": [], "epoch_dead_latents": [], "epoch_scores": []}
    rule_epoch = None
    for epoch in range(1, cfg.max_epochs + 1):
        recon, aux, fired = _epoch(sae, optimizer, x_all, cfg, dead, aux_k, mse_scale)
        if not (math.isfinite(recon) and math.isfinite(aux)):
            raise ValueError(f"k {k}, seed {seed}: the training loss is not finite at epoch {epoch}")
        dead = ~fired
        history["epoch_losses"].append(recon)
        history["epoch_aux_losses"].append(aux)
        history["epoch_dead_latents"].append(int(dead.sum().item()))
        if track_error:
            history["epoch_scores"].append(score(sae, rows, device))
        if rule_epoch is None and stopping_epoch(history["epoch_losses"][-2:], cfg.tolerance):
            rule_epoch = epoch
        if rule_epoch is not None and cfg.stop_early:
            break
    epochs_run = len(history["epoch_losses"])
    record = {"k": k, "seed": seed, "n_latents": sae.n_latents, "aux_k": aux_k, "rows": rows.shape[0],
              "epochs_run": epochs_run, "stopped_early": cfg.stop_early and rule_epoch is not None,
              "rule_epoch": rule_epoch, **history, "seconds": time.perf_counter() - t0}
    if not track_error:
        del record["epoch_scores"]
    log(f"\tk {k}, seed {seed}: {epochs_run} epochs ({'stopped' if record['stopped_early'] else 'at the limit'}), "
        f"final loss {history['epoch_losses'][-1]:.6g}, {history['epoch_dead_latents'][-1]} dead")
    return sae, record


def _fit_and_score(rows, k, seed, cfg, device, log):
    sae, fit = fit_topk(rows, k, seed, cfg, device, log)
    return {"k": k, "seed": seed, **score(sae, rows, device), "fit": fit}


def model_topk(acts: torch.Tensor, seeds: Sequence[int], ks: Sequence[int] = K_VALUES,
               condition: str = "standardize", reference_norm: float | None = None,
               cfg: TopKConfig | None = None, device: torch.device | None = None, log: Callable = print) -> dict:
    """Every k at every seed for one model and condition, the condition applied once. The model's error at each k
    is the mean over the seeds; every fit is recorded."""
    _check(acts)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must be distinct, and at least one: {seeds}")
    cfg = cfg or TopKConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, info = apply_condition(acts, condition, reference_norm)
    rows = to_rows(x)
    del x  # to_rows copies; keep one float32 copy of the activations, not two
    fits = [_fit_and_score(rows, k, seed, cfg, device, log) for k in ks for seed in seeds]
    error = {k: sum(f["error"] for f in fits if f["k"] == k) / len(seeds) for k in ks}
    return {"condition": condition, "rows": rows.shape[0], "transform": info, "config": asdict(cfg),
            "version": VERSION, "seeds": list(seeds), "error": error, "fits": fits}


def measure_topk(acts: torch.Tensor, seed: int, k: int = PRIMARY_K, condition: str = "standardize",
                 reference_norm: float | None = None, cfg: TopKConfig | None = None,
                 device: torch.device | None = None, log: Callable = print) -> dict:
    """One fit: transform by condition, train on every row at this k and seed, and score every row."""
    result = model_topk(acts, [seed], [k], condition, reference_norm, cfg, device, log)
    (fit,) = result.pop("fits")
    for key in ("seeds", "error"):
        del result[key]
    return {**result, **fit}
