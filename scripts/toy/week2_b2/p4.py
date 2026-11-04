"""Week 2, task B2: P4, and the superposition range.

P4: the standard arm's mean FPD (week 2, B1: scripts/toy/week2_b1/standard_grid.json) against the fpernice
reproduction's saved values, at fpernice's sparsities, the team's means interpolated linearly in log(1 − S).
fpernice's grid runs to S = 0.97 and the team's, Gorton and Lewis's, to S = 0.9; nothing is extrapolated, so
fpernice's sparsities outside the team's grid are listed and not compared. The reference file is downloaded once,
from the commit and with the digest in config.toml, to states/reference/ (never committed); none of fpernice's code
is read.

The superposition range, the sparsities where the standard arm's mean FPD exceeds 1.1, is computed only if P4
passes or passes with gaps recorded. On any other outcome the script records it, prints what to do, and exits with
status 1. Nothing is tuned toward fpernice's values. Writes p4.json beside this script.

    uv run python scripts/toy/week2_b2/p4.py
"""

import dataclasses
import hashlib
import json
import math
import sys
import urllib.request
from pathlib import Path

from iuha.config import ROOT, load
from iuha.provenance import code_version
from iuha.toy.p4 import (
    DIFFERS,
    PROCEED,
    CheckSettings,
    gaps,
    interpolate_in_log_density,
    load_reference,
    p4_outcome,
    range_after_p4,
)
from iuha.toy.settings import ToySettings

STANDARD_GRID = ROOT / "scripts" / "toy" / "week2_b1" / "standard_grid.json"
OUT = Path(__file__).with_name("p4.json")
MAX_REFERENCE_BYTES = 1 << 20  # the pinned file is 4 KB; anything larger is not it


def fetch(url, sha256):
    """The reference file, downloaded once into its own folder under states/, checked against its digest before it
    is written, and written whole under a temporary name before it takes its own."""
    path = ROOT / "states" / "reference" / f"fpernice_metrics_{sha256[:12]}.npz"
    if path.exists():
        return path
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read(MAX_REFERENCE_BYTES + 1)
    except OSError as error:
        raise SystemExit(f"could not download the P4 reference from {url}: {error}") from error
    if len(data) > MAX_REFERENCE_BYTES:
        raise SystemExit(f"the P4 reference at {url} is larger than {MAX_REFERENCE_BYTES} bytes")
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise SystemExit(f"the P4 reference at {url} has sha256 {digest}, not the configured {sha256}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_bytes(data)
    partial.replace(path)
    return path


def standard_arm(settings, path=STANDARD_GRID):
    """B1's per-sparsity means, after checking they were made with this config's settings, on its grid, with every
    restart, and that every mean FPD is finite and positive."""
    results = json.loads(Path(path).read_text())
    if results["settings"] != dataclasses.asdict(settings):
        raise SystemExit(f"{path} was made with other settings than config.toml's [toy]")
    cells = results["by_sparsity"]
    grid = settings.sparsity_grid()
    if len(cells) != len(grid) or not all(math.isclose(c["sparsity"], s) for c, s in zip(cells, grid, strict=True)):
        raise SystemExit(f"{path} is not on the config's sparsity grid")
    if any(c["restarts"] != settings.restarts for c in cells):
        raise SystemExit(f"{path} lacks some restarts")
    if not all(isinstance(c["fpd_mean"], float) and math.isfinite(c["fpd_mean"]) and c["fpd_mean"] > 0
               for c in cells):
        raise SystemExit(f"{path} has a mean FPD that is not finite and positive")
    return results, cells


def compare(cells, reference, checks):
    """One row per reference sparsity: the team's interpolated mean FPD and its gap, or why it is not compared."""
    grid = [c["sparsity"] for c in cells]
    team = interpolate_in_log_density(grid, [c["fpd_mean"] for c in cells], reference["sparsity"])
    compared, outside = [], []
    for s, ref, ours in zip(reference["sparsity"], reference["fpd_std"], team, strict=True):
        if ours is None:
            side = f"above the team's grid, which ends at S = {max(grid):.4g}" if s > max(grid) else \
                f"below the team's grid, which starts at S = {min(grid):.4g}"
            outside.append({"sparsity": s, "fpernice_fpd": ref, "reason": side})
        else:
            (gap,) = gaps([ours], [ref])
            compared.append({"sparsity": s, "fpernice_fpd": ref, "team_mean_fpd": ours, "gap": gap,
                             "within_pass_gap": abs(gap) <= checks.p4_pass_gap})
    return compared, outside


def describe_range(cells, indices, threshold):
    """The range's extent, in one shape whether it is empty, partial, or every sparsity."""
    entry = {
        "threshold": threshold,
        "indices": list(indices),
        "sparsities": [cells[k]["sparsity"] for k in indices],
        "count": len(indices),
        "contiguous": list(indices) == list(range(indices[0], indices[-1] + 1)) if indices else None,
        "lowest_sparsity_mean_fpd": cells[indices[0]]["fpd_mean"] if indices else None,
    }
    if not indices:
        entry["note"] = "empty: post it; the mentor decides the threshold"
    elif len(indices) == len(cells):
        entry["note"] = "covers every sparsity: post it; the mentor decides the threshold"
    return entry


def main():
    settings = ToySettings.from_config(load()["toy"])
    checks = CheckSettings.from_config(load()["toy_checks"])
    results, cells = standard_arm(settings)
    reference = load_reference(fetch(checks.p4_reference, checks.p4_reference_sha256), checks.p4_reference_sha256)

    compared, outside = compare(cells, reference, checks)
    outcome = p4_outcome([row["gap"] for row in compared], checks.p4_pass_gap, checks.p4_gap_limit)
    indices = range_after_p4(outcome, [c["fpd_mean"] for c in cells], checks.superposition_fpd)
    report = {
        "task": "Week 2 B2: P4, the standard arm's mean FPD against the fpernice reproduction; the superposition range",
        "code": code_version(("src", "config.toml", "scripts/toy")),
        "checks": {name: getattr(checks, name) for name in ("p4_pass_gap", "p4_gap_limit", "superposition_fpd")},
        "reference": {
            "url": checks.p4_reference,
            "sha256": checks.p4_reference_sha256,
            "arrays_read": ["sparsity", "density (checked as 1 - sparsity)", "fpd_std"],
            "note": "fpernice-google/superposition-adversarial-toy, one seed, 10,000 steps, batch 4,096; "
            "FPD = ||W||_F^2 / m, m = 20 (its README), as in this project",
        },
        "team": {
            "source": str(STANDARD_GRID.relative_to(ROOT)),
            "code": results["code"],
            "restarts": settings.restarts,
            "interpolation": "the team's mean FPD over restarts, linear in log(1 - S) between grid sparsities",
        },
        "compared": compared,
        "not_compared": outside,
        "p4": outcome,
        "superposition_range": None if indices is None else describe_range(cells, indices, checks.superposition_fpd),
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")

    print(f"{'S':>7} {'fpernice':>9} {'team':>7} {'gap':>8}")
    for row in compared:
        print(f"{row['sparsity']:7.4f} {row['fpernice_fpd']:9.3f} {row['team_mean_fpd']:7.3f} {row['gap']:+8.1%}")
    for row in outside:
        print(f"{row['sparsity']:7.4f} {row['fpernice_fpd']:9.3f}       -  not compared: {row['reason']}")
    print(f"\nP4: {outcome}")
    if indices is not None:
        r = report["superposition_range"]
        extent = f", S = {r['sparsities'][0]:.4f} to {r['sparsities'][-1]:.4f}, contiguous: {r['contiguous']}"
        print(f"superposition range (mean FPD > {checks.superposition_fpd}): {r['count']} of {len(cells)} sparsities"
              + (extent if indices else "") + (f"; {r['note']}" if "note" in r else ""))
    print(f"written to {OUT}")
    if outcome not in PROCEED:
        print("Stop: post it and fix the code before the superposition range is computed (task B2)." if
              outcome == DIFFERS else "The rule does not cover these gaps: post them for the mentor to decide.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
