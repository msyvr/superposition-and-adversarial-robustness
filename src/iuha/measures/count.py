"""The count autoencoder: effective feature count (Bereska et al.), one implementation for every task.

Lives at src/iuha/measures/count.py so B, D and every later week call the same code.

Contract
--------
Input
    Activations as a tensor [images, channels, positions]. A conv stage
    [N, C, H, W] becomes [N, C, H*W] (see `from_conv`); a toy code has one
    position, [N, C, 1]. The caller passes the condition and, for the global
    rescale, the reference norm.
Evaluation mode
    `load_for_measurement` calls model.eval(); `extract_activations` asserts that
    no module is in training mode before extracting. (Bereska et al.'s loader
    leaves the model in training mode and they extract one image at a time, so
    batch normalization would otherwise use each image's own statistics.)
Autoencoder
    Tied weights, ReLU, l1 at lambda = 0.1, expansion 4 (the dictionary size is
    an argument: 200 atoms for the toy), Adam at 1e-3, batch 128, up to 800
    epochs with patience 50. Copied from their sae.py (Xavier-uniform encoder,
    zero encoder bias, no decoder bias, loss = MSE + lambda * mean|z|, early
    stopping on the epoch's mean training loss), with two fixes: patience is an
    argument (theirs is fixed at 10), and the best state is kept with
    copy.deepcopy (their .copy() still points at the live weights).
Seeds and samples
    The autoencoder seed seeds torch (initialisation, shuffling) and the draw of
    the 10,000 fitting rows from all image x position rows of the 10,000 images.
    The count is taken over all images' activations, summed over positions.
Mean activation norm
    Mean, over all image x position rows, of each row's l2 norm. Computed for
    clean and adversarial inputs separately. Feeds the global rescale, the norm
    ratio and the calibration.
Standardization
    Per-channel mean and standard deviation over all measurement rows.
Fits per model and condition
    Clean inputs at seeds s1, s2; adversarial inputs at s1, s2, which at
    epsilon = 0 (adversarial inputs equal clean ones) become s3, s4 on the clean
    activations. Model count = mean(clean mean, adversarial mean). Every fit's
    count is recorded.
"""
from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

VERSION = "count.py 2026-10-28 v2"
CONDITIONS = ("raw", "rescale", "standardize")


@dataclass(frozen=True)
class AEConfig:
    """Autoencoder settings. Defaults are the contract's."""
    l1_lambda: float = 0.1
    expansion: float = 4.0          # dictionary = expansion x channels unless dictionary_size is given
    learning_rate: float = 1e-3
    batch_size: int = 128
    max_epochs: int = 800
    patience: int = 50              # their train_sae hard-codes 10
    n_fit_rows: int = 10_000


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------
def from_conv(x: torch.Tensor) -> torch.Tensor:
    """[N, C, H, W] -> [N, C, H*W]; [N, C] (a toy code) -> [N, C, 1]."""
    if x.dim() == 4:
        return x.flatten(2)
    if x.dim() == 2:
        return x.unsqueeze(-1)
    if x.dim() == 3:
        return x
    raise ValueError(f"expected 2, 3 or 4 dimensions, got shape {tuple(x.shape)}")


def _check(acts: torch.Tensor) -> None:
    if acts.dim() != 3:
        raise ValueError(f"activations must be [images, channels, positions], got {tuple(acts.shape)}")


def to_rows(acts: torch.Tensor) -> torch.Tensor:
    """[N, C, P] -> [N*P, C]; row n*P + p is image n at position p (the authors' order)."""
    _check(acts)
    n, c, p = acts.shape
    return acts.permute(0, 2, 1).reshape(n * p, c)


# ---------------------------------------------------------------------------
# Model handling: evaluation mode
# ---------------------------------------------------------------------------
def load_for_measurement(model: nn.Module) -> nn.Module:
    """Put a freshly loaded model in evaluation mode (call right after loading)."""
    model.eval()
    assert not model.training
    return model


@torch.no_grad()
def extract_activations(model: nn.Module, images: torch.Tensor, module_name: str,
                        batch_size: int = 500, device: torch.device | None = None) -> torch.Tensor:
    """Output of `module_name` for every image, as a CPU tensor [N, C, positions].

    Asserts evaluation mode first; batching is then equivalent to one image at a time.
    """
    assert not model.training, "call load_for_measurement(model) (model.eval()) before extracting"
    assert not any(m.training for m in model.modules()), "a submodule is in training mode"
    device = device or next(model.parameters()).device
    module = model.get_submodule(module_name)
    captured = []
    handle = module.register_forward_hook(lambda m, i, o: captured.append(from_conv(o.detach()).cpu()))
    try:
        for start in range(0, len(images), batch_size):
            model(images[start:start + batch_size].to(device))
    finally:
        handle.remove()
    return torch.cat(captured)


# ---------------------------------------------------------------------------
# Statistics over all measurement rows (float64, in chunks of images)
# ---------------------------------------------------------------------------
def mean_activation_norm(acts: torch.Tensor, chunk: int = 1000) -> float:
    """Mean over all image x position rows of each row's l2 norm."""
    _check(acts)
    total, rows = 0.0, 0
    for i in range(0, acts.shape[0], chunk):
        a = acts[i:i + chunk].double()
        norms = a.pow(2).sum(dim=1).sqrt()          # [b, P]: one norm per row
        total += norms.sum().item()
        rows += norms.numel()
    return total / rows


def channel_stats(acts: torch.Tensor, chunk: int = 1000):
    """Per-channel mean and population standard deviation over all rows."""
    _check(acts)
    c = acts.shape[1]
    s = torch.zeros(c, dtype=torch.float64)
    sq = torch.zeros(c, dtype=torch.float64)
    rows = 0
    for i in range(0, acts.shape[0], chunk):
        a = acts[i:i + chunk].double()
        s += a.sum(dim=(0, 2))
        sq += a.pow(2).sum(dim=(0, 2))
        rows += a.shape[0] * a.shape[2]
    mean = s / rows
    std = (sq / rows - mean ** 2).clamp_min(0).sqrt()
    return mean, std


def apply_condition(acts: torch.Tensor, condition: str, reference_norm: float | None = None, chunk: int = 100):
    """Returns (transformed activations [N, C, P] float32, info dict).

    The rescale and standardize conditions are computed in float64 one chunk of images at a time and written into a
    float32 output, so the peak memory is the activations plus the output plus one chunk, not two full float64
    copies. Each element is computed exactly as before, so the output is bit-for-bit the unchunked one.
    """
    _check(acts)
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}, got {condition!r}")
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
        raise ValueError(f"chunk must be a positive integer, got {chunk!r}")
    own_norm = mean_activation_norm(acts)
    info = {"condition": condition, "mean_activation_norm": own_norm}
    if condition == "raw":
        return acts.float(), info
    if condition == "rescale" and (reference_norm is None or reference_norm <= 0):
        raise ValueError("the global rescale needs a positive reference_norm")
    out = torch.empty(acts.shape, dtype=torch.float32, device=acts.device)
    if condition == "rescale":
        scale = reference_norm / own_norm
        info.update(reference_norm=reference_norm, scale=scale)
        for i in range(0, acts.shape[0], chunk):
            out[i:i + chunk] = (acts[i:i + chunk].double() * scale).float()
        return out, info
    # standardize
    mean, std = channel_stats(acts)
    # Dead or constant channels (e.g. ReLU channels that never fire) have zero spread: dividing by it
    # would give NaN or inf. They become 0 after centering. The tolerance catches float round-off.
    constant = std <= 1e-12 * max(float(std.max()), 1.0)
    safe_std = torch.where(constant, torch.ones_like(std), std)
    for i in range(0, acts.shape[0], chunk):
        out[i:i + chunk] = ((acts[i:i + chunk].double() - mean[None, :, None]) / safe_std[None, :, None]).float()
    info.update(constant_channels=int(constant.sum().item()))
    return out, info


# ---------------------------------------------------------------------------
# Autoencoder (as in Bereska et al.'s sae.py)
# ---------------------------------------------------------------------------
class TiedSAE(nn.Module):
    def __init__(self, input_dim: int, dictionary_size: int):
        super().__init__()
        self.input_dim, self.dictionary_size = input_dim, dictionary_size
        self.encoder = nn.Linear(input_dim, dictionary_size)
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.encoder(x))

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return z, F.linear(z, self.encoder.weight.t())


def ae_loss(sae: TiedSAE, x: torch.Tensor, l1_lambda: float):
    z, recon = sae(x)
    reconstruction = F.mse_loss(recon, x)
    sparsity = l1_lambda * z.abs().mean()           # mean over batch and atoms, as theirs
    return reconstruction + sparsity, reconstruction, sparsity


def _checksum(state: dict) -> float:
    return float(sum(v.double().abs().sum().item() for v in state.values()))


def draw_fit_rows(acts: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    """n rows drawn without replacement from all image x position rows, by `seed`."""
    _check(acts)
    n_img, _, p = acts.shape
    total = n_img * p
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(total, generator=g)[:min(n, total)]
    return acts[idx // p, :, idx % p]               # [n, C], no copy of all rows


def fit_autoencoder(rows: torch.Tensor, dictionary_size: int, seed: int, cfg: AEConfig,
                    device: torch.device, log: Callable = print):
    """Train one tied SAE. Returns (sae with best state loaded, record)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)                          # initialisation and shuffling
    sae = TiedSAE(rows.shape[1], dictionary_size).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=cfg.learning_rate)
    x_all = rows.to(device).float()
    n = x_all.shape[0]

    best_loss, best_epoch, best_state, best_sum = math.inf, 0, None, None
    epochs_run, stopped_early, epoch_loss = 0, False, math.nan
    for epoch in range(cfg.max_epochs):
        sae.train()
        perm = torch.randperm(n).to(device)          # global generator, seeded above
        total, n_batches = 0.0, 0
        for start in range(0, n, cfg.batch_size):
            x = x_all[perm[start:start + cfg.batch_size]]
            opt.zero_grad()
            loss, _, _ = ae_loss(sae, x, cfg.l1_lambda)
            loss.backward()
            opt.step()
            total += loss.item()
            n_batches += 1
        epoch_loss = total / n_batches                # mean of batch losses, as theirs
        epochs_run = epoch + 1
        if epoch_loss < best_loss:
            best_loss, best_epoch = epoch_loss, epoch
            best_state = copy.deepcopy(sae.state_dict())   # the fix: a real copy
            best_sum = _checksum(best_state)
        elif cfg.patience > 0 and epoch - best_epoch >= cfg.patience:
            stopped_early = True
            break

    if best_state is None:
        raise ValueError(f"seed {seed}: no epoch improved on the initial loss "
                         f"(last epoch loss {epoch_loss}); a NaN loss is the usual cause")
    final_sum = _checksum(sae.state_dict())          # before loading the best state back
    sae.load_state_dict(best_state)
    sae.eval()
    with torch.no_grad():
        _, rec, spa = ae_loss(sae, x_all, cfg.l1_lambda)
    record = {
        "seed": seed, "dictionary_size": dictionary_size, "fit_rows": n,
        "epochs_run": epochs_run, "best_epoch": best_epoch + 1, "stopped_early": stopped_early,
        "best_epoch_mean_loss": best_loss,
        "fit_reconstruction_loss": rec.item(), "fit_sparsity_loss": spa.item(),
        "best_state_checksum": best_sum, "final_state_checksum": final_sum,
        "loaded_state_checksum": _checksum(sae.state_dict()),
        "seconds": time.perf_counter() - t0,
    }
    log(f"\tseed {seed}: {epochs_run} epochs (best {best_epoch + 1}), "
        f"loss {best_loss:.3e}, {record['seconds']:.0f} s")
    return sae, record


# ---------------------------------------------------------------------------
# The count (as in their measure_superposition / calculate_feature_metrics)
# ---------------------------------------------------------------------------
def count_from_atom_totals(totals: torch.Tensor):
    """p_i = total |z_i| / sum; count = exp(H(p)) with their 1e-10 smoothing.

    Returns (count, entropy, atoms that ever fire).
    """
    totals = totals.double().abs()
    s = totals.sum()
    if s <= 0:
        return float("nan"), float("nan"), 0
    p = totals / s
    p = p + 1e-10
    p = p / p.sum()
    h = -(p * p.log()).sum().item()
    return math.exp(h), h, int((totals > 0).sum().item())


@torch.no_grad()
def atom_totals(sae: TiedSAE, acts: torch.Tensor, device: torch.device, chunk: int = 500) -> torch.Tensor:
    """Sum over all images of (|z| summed over positions), per atom.

    Their code takes, per atom, the mean over images of z summed over positions;
    the mean and the sum give the same p.
    """
    n, _, p = acts.shape
    totals = torch.zeros(sae.dictionary_size, dtype=torch.float64)
    for i in range(0, n, chunk):
        x = to_rows(acts[i:i + chunk]).to(device).float()       # [b*P, C]
        z = sae.encode(x).reshape(-1, p, sae.dictionary_size)  # [b, P, D]
        totals += z.sum(dim=1).abs().sum(dim=0).double().cpu()
    return totals


def measure_count(acts: torch.Tensor, seed: int, condition: str = "raw",
                  reference_norm: float | None = None, dictionary_size: int | None = None,
                  cfg: AEConfig | None = None, device: torch.device | None = None,
                  log: Callable = print) -> dict:
    """One fit: transform by `condition`, fit on 10,000 rows drawn by `seed`, count over all images."""
    _check(acts)
    cfg = cfg or AEConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, info = apply_condition(acts, condition, reference_norm)
    dictionary_size = dictionary_size or int(acts.shape[1] * cfg.expansion)
    rows = draw_fit_rows(x, cfg.n_fit_rows, seed)
    sae, fit = fit_autoencoder(rows, dictionary_size, seed, cfg, device, log)
    count, entropy, alive = count_from_atom_totals(atom_totals(sae, x, device))
    return {
        "count": count, "entropy": entropy, "atoms_firing": alive,
        "images": acts.shape[0], "channels": acts.shape[1], "positions": acts.shape[2],
        "transform": info, "fit": fit, "ae_config": asdict(cfg), "version": VERSION,
    }


def model_count(clean: torch.Tensor, seeds: Sequence[int], condition: str = "raw",
                adversarial: torch.Tensor | None = None, epsilon: float = 0.0,
                reference_norm: float | None = None, dictionary_size: int | None = None,
                cfg: AEConfig | None = None, device: torch.device | None = None,
                log: Callable = print) -> dict:
    """Four fits for one model and condition; model count = mean(clean mean, adversarial mean).

    seeds = (s1, s2, s3, s4). At epsilon = 0 the adversarial inputs equal the clean
    ones, so the adversarial fits use s3, s4 on the clean activations; otherwise
    they use s1, s2 on `adversarial`.
    """
    if len(seeds) != 4:
        raise ValueError("pass the team's four autoencoder seeds (s1, s2, s3, s4)")
    s1, s2, s3, s4 = seeds
    if epsilon == 0:
        adv_input, adv_seeds = clean, (s3, s4)
    else:
        if adversarial is None:
            raise ValueError("epsilon > 0 needs the adversarial activations")
        adv_input, adv_seeds = adversarial, (s1, s2)

    fits = []
    for label, acts, run_seeds in (("clean", clean, (s1, s2)), ("adversarial", adv_input, adv_seeds)):
        for s in run_seeds:
            log(f"{condition} | {label} | seed {s}")
            r = measure_count(acts, s, condition, reference_norm, dictionary_size, cfg, device, log)
            r["input"] = label
            fits.append(r)

    clean_mean = sum(f["count"] for f in fits if f["input"] == "clean") / 2
    adv_mean = sum(f["count"] for f in fits if f["input"] == "adversarial") / 2
    return {
        "count": (clean_mean + adv_mean) / 2,
        "clean_mean": clean_mean, "adversarial_mean": adv_mean,
        "fit_counts": [f["count"] for f in fits],
        "condition": condition, "epsilon": epsilon, "seeds": list(seeds),
        "adversarial_equals_clean": epsilon == 0,
        "mean_activation_norm": {"clean": fits[0]["transform"]["mean_activation_norm"],
                                 "adversarial": fits[2]["transform"]["mean_activation_norm"]},
        "fits": fits, "version": VERSION,
    }
