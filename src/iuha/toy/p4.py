"""P4 and the superposition range (the proposal's Preconditions and checks and Toy sweep; week 2, task B2).

Written by team iuha. P4 compares the standard arm's mean FPD with the fpernice reproduction's saved values. That
repository has no license, so only its data file is read (load_reference), and none of its code is copied.
"""

import dataclasses
import hashlib
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PASS = "pass"
PASS_WITH_GAPS = "pass with gaps recorded"
DIFFERS = "the code differs from the proposal's toy"
UNCOVERED = "not covered by the rule"
OUTCOMES = (PASS, PASS_WITH_GAPS, DIFFERS, UNCOVERED)
PROCEED = (PASS, PASS_WITH_GAPS)  # the research doc's table: proceed on these; stop and post on the others

PINNED_RAW_URL = re.compile(r"^https://raw\.githubusercontent\.com/[^/]+/[^/]+/[0-9a-f]{40}/.+$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class CheckSettings:
    p4_reference: str
    p4_reference_sha256: str
    p4_pass_gap: float
    p4_gap_limit: float
    superposition_fpd: float

    @classmethod
    def from_config(cls, section: dict) -> "CheckSettings":
        names = {f.name for f in dataclasses.fields(cls)}
        missing, extra = names - section.keys(), section.keys() - names
        if missing or extra:
            raise ValueError(f"[toy_checks] keys missing: {sorted(missing)}, unexpected: {sorted(extra)}")
        return cls(**section)

    def __post_init__(self) -> None:
        if not PINNED_RAW_URL.match(self.p4_reference):
            raise ValueError("[toy_checks] p4_reference must be a raw.githubusercontent.com URL pinned to a commit")
        if not SHA256.match(self.p4_reference_sha256):
            raise ValueError("[toy_checks] p4_reference_sha256 must be 64 lowercase hex digits")
        if not 0 < self.p4_pass_gap < self.p4_gap_limit:
            raise ValueError("[toy_checks] gaps must satisfy 0 < p4_pass_gap < p4_gap_limit")
        if not self.superposition_fpd > 0:
            raise ValueError("[toy_checks] superposition_fpd must be positive")


def load_reference(path, sha256):
    """The reference's sparsities and standard-arm FPD, after checking the file's digest, that its density is
    1 − sparsity, and that every FPD is finite and positive. The bytes that are hashed are the bytes loaded; pickled
    objects are refused, and no other array is read."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(f"{path} has sha256 {digest}, not the configured {sha256}; delete it to download it again")
    with np.load(io.BytesIO(data), allow_pickle=False) as saved:
        sparsity, density, fpd = (saved[name].astype(np.float64) for name in ("sparsity", "density", "fpd_std"))
    if not (sparsity.shape == density.shape == fpd.shape) or not np.allclose(density, 1 - sparsity, atol=1e-5):
        raise ValueError(f"{path}: density is not 1 - sparsity at every point")
    if not (np.isfinite(fpd).all() and (fpd > 0).all()):
        raise ValueError(f"{path}: an FPD is not finite and positive")
    return {"sparsity": sparsity.tolist(), "fpd_std": fpd.tolist()}


def interpolate_in_log_density(grid, values, targets):
    """values, given at the sparsities in grid, at each target sparsity: linear in log(1 − S), the coordinate in
    which both grids are evenly spaced. None for a target outside the grid; nothing is extrapolated."""
    x = np.log1p(-np.asarray(grid, dtype=np.float64))
    order = np.argsort(x)
    xp, fp = x[order], np.asarray(values, dtype=np.float64)[order]
    result = []
    for target in targets:
        t = math.log1p(-target)
        result.append(float(np.interp(t, xp, fp)) if xp[0] <= t <= xp[-1] else None)
    return result


def gaps(team, reference):
    """Each team value's relative gap from the reference value: team / reference − 1."""
    return [t / r - 1 for t, r in zip(team, reference, strict=True)]


def p4_outcome(gap_values, pass_gap, gap_limit):
    """The research doc's B2 rule. The rule leaves one case out: gaps all of one sign, some above pass_gap but not
    all, none above gap_limit. That case is reported as UNCOVERED, for the mentor to decide."""
    if not gap_values:
        raise ValueError("P4 needs at least one compared sparsity")
    if not all(math.isfinite(g) for g in gap_values):
        raise ValueError(f"P4 got a gap that is not finite: {gap_values}")
    sizes = [abs(g) for g in gap_values]
    if all(s <= pass_gap for s in sizes):
        return PASS
    if any(s > gap_limit for s in sizes):
        return DIFFERS
    if all(g > pass_gap for g in gap_values) or all(g < -pass_gap for g in gap_values):
        return DIFFERS
    if any(g > 0 for g in gap_values) and any(g < 0 for g in gap_values):
        return PASS_WITH_GAPS
    return UNCOVERED


def superposition_range(mean_fpd, threshold):
    """The indices of the sparsities whose mean FPD is strictly above threshold. They need not be contiguous."""
    return tuple(k for k, fpd in enumerate(mean_fpd) if fpd > threshold)


def range_after_p4(outcome, mean_fpd, threshold):
    """The superposition range, computed only when P4's outcome allows proceeding (pass, or pass with gaps
    recorded); None otherwise, since the code must be fixed or the mentor must decide first."""
    return superposition_range(mean_fpd, threshold) if outcome in PROCEED else None
