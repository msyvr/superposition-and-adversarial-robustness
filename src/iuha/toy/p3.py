"""P3: the count autoencoder on the toy's standard arm (the proposal's Preconditions and checks; week 2, task B3).

Written by team iuha. The count is count.py's (task C3), so the toy and every real network share one implementation:
a 200-atom dictionary fitted to each model's hidden codes in count.py's three conditions, at two seeds. P3 reads the
raw condition's count against the stored count; the other two conditions are recorded for week 3.
"""

import dataclasses
import math
import statistics
from dataclasses import dataclass

import torch
from scipy import stats

from iuha.measures.count import CONDITIONS, AEConfig, measure_count

from .data import fresh_batches
from .utils import set_seed

PASS = "pass"
FAIL = "fail"
CPU = torch.device("cpu")
CONTRACT = AEConfig()  # count.py's autoencoder as its contract sets it; frozen, so one shared default is safe


@dataclass(frozen=True)
class P3Settings:
    count_codes: int
    count_dictionary_size: int
    count_seeds: tuple[int, ...]
    p3_spearman: float

    @classmethod
    def from_config(cls, section: dict) -> "P3Settings":
        names = {f.name for f in dataclasses.fields(cls)}
        missing, extra = names - section.keys(), section.keys() - names
        if missing or extra:
            raise ValueError(f"[toy_p3] keys missing: {sorted(missing)}, unexpected: {sorted(extra)}")
        return cls(**{**section, "count_seeds": tuple(section["count_seeds"])})

    def __post_init__(self) -> None:
        for name in ("count_codes", "count_dictionary_size"):
            if not getattr(self, name) > 0:
                raise ValueError(f"[toy_p3] {name} must be positive")
        if not self.count_seeds or len(set(self.count_seeds)) != len(self.count_seeds):
            raise ValueError("[toy_p3] count_seeds must be distinct, and at least one")
        if not 0 < self.p3_spearman <= 1:
            raise ValueError("[toy_p3] p3_spearman must be in (0, 1]")


def hidden_codes(model, sparsity, restart, settings, n):
    """The hidden codes h = W x of the first n inputs that B1's code statistics read (readouts.code_statistics): the
    measuring seed, measure_seed_offset + restart, then batches of batch_size in order. One row per input."""
    set_seed(settings.measure_seed_offset + restart)
    batches = fresh_batches(sparsity, settings.batch_size, math.ceil(n / settings.batch_size), settings.n_features)
    with torch.no_grad():
        inputs = torch.cat([x for x, _ in batches])[:n]
        return inputs @ model.w.T


def _silent(*_args, **_kwargs):
    """count.py logs every fit; 1,800 fits on eight processes would bury the progress lines."""


def count_fits(codes, reference_norm, p3, cfg=CONTRACT, device=CPU):
    """count.py's count of one model's codes in each of its three conditions, at each seed. A toy code has one
    position (count.py's contract). The global rescale scales the codes to reference_norm, the standard arm's mean
    code norm at the model's sparsity (task B3)."""
    acts = codes.unsqueeze(-1)
    fits = []
    for condition in CONDITIONS:
        for seed in p3.count_seeds:
            norm = reference_norm if condition == "rescale" else None
            result = measure_count(acts, seed, condition, norm, p3.count_dictionary_size, cfg, device, _silent)
            fit = result["fit"]
            fits.append({
                "condition": condition,
                "seed": seed,
                "count": result["count"],
                "atoms_firing": result["atoms_firing"],
                "mean_activation_norm": result["transform"]["mean_activation_norm"],
                "scale": result["transform"].get("scale"),
                "epochs_run": fit["epochs_run"],
                "best_epoch": fit["best_epoch"],
                "stopped_early": fit["stopped_early"],
                "seconds": fit["seconds"],
            })
    return fits


def condition_means(fits):
    """Each condition's count: the mean over seeds."""
    return {c: statistics.fmean(f["count"] for f in fits if f["condition"] == c) for c in CONDITIONS}


def spearman(counts, stored_counts):
    """Spearman's correlation of counts with the stored count across every model; ties take average ranks, as in
    scipy. Refuses what it cannot judge: a count that is not finite, unequal lengths, fewer than three models, or
    either side never varying."""
    if len(counts) != len(stored_counts):
        raise ValueError(f"{len(counts)} counts against {len(stored_counts)} stored counts")
    if len(counts) < 3:
        raise ValueError("a correlation across models needs at least three")
    if not all(math.isfinite(v) for v in counts):
        raise ValueError("a count is not finite")
    if len(set(stored_counts)) < 2 or len(set(counts)) < 2:
        raise ValueError("one side is the same for every model, so no correlation is defined")
    return float(stats.spearmanr(counts, stored_counts).statistic)


def p3_outcome(raw_counts, stored_counts, threshold):
    """P3: Spearman's correlation of the raw count with the stored count, and whether it is at least threshold."""
    rho = spearman(raw_counts, stored_counts)
    return rho, PASS if rho >= threshold else FAIL
