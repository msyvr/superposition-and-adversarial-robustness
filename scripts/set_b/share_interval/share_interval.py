"""An interval for the share of the count's slope that the global rescale removes (exploratory, unregistered).

The registered primary reports the share Delta / R_P (0.095 on the five-run set (b) models at layer4.1) without an
interval. This script gives a 95% percentile bootstrap interval for it: models are resampled with replacement within
each training epsilon (five per epsilon), paired across the raw and rescaled conditions, and decision.activation_outcome
is rerun on each resample, so each resample is normalized by its own epsilon = 0 mean as the registered computation
is. The resampling scheme, the number of resamples and the seed are conventions set here, not registered.

Inputs are committed per-model values only (the same files as clean_input_slopes.py); the point estimate is checked
against the registered primary before the interval is computed.

    uv run python scripts/set_b/share_interval/share_interval.py
"""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

from iuha import decision

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "scripts/set_b/week5_c4/c1_values_t4_ref.csv"
RESCALE = ROOT / "scripts/set_b/week5_c4/c1_values_t4x5_ref.csv"
PRIMARY = ROOT / "scripts/set_b/week5_c5/c4_primary_t4x5_ref.json"
RESAMPLES = 10_000
SEED = 2026121201


def rows(path: Path, condition: str) -> dict[tuple[float, str], dict]:
    with path.open(encoding="utf-8") as f:
        out = {(float(r["epsilon"]), r["run"]): r for r in csv.DictReader(f)
               if r["condition"] == condition and r["stage"] == "layer4.1" and r["group"] in ("t4", "adversarial")}
    if len(out) != 20:
        raise SystemExit(f"{path.name}: expected 20 models in condition {condition}, found {len(out)}")
    return out


def share(keys, raw, rescale, column="count") -> float:
    eps = [k[0] for k in keys]
    r = decision.activation_outcome([float(raw[k][column]) for k in keys], [float(rescale[k][column]) for k in keys],
                                    eps, decision.PUBLISHED_SIGN["count"],
                                    [float(raw[k]["mean_norm_clean"]) for k in keys])
    return r.delta.estimate / r.r_p.estimate


def main() -> None:
    raw, rescale = rows(RAW, "raw"), rows(RESCALE, "rescale")
    keys = sorted(raw)
    point = share(keys, raw, rescale)
    registered = json.loads(PRIMARY.read_text(encoding="utf-8"))["measures"]["count"]
    if not math.isclose(point, registered["delta"]["estimate"] / registered["r_p"]["estimate"], rel_tol=1e-9):
        raise SystemExit("the share does not reproduce the registered primary")
    by_eps: dict[float, list] = {}
    for k in keys:
        by_eps.setdefault(k[0], []).append(k)
    rng = random.Random(SEED)
    draws = []
    for _ in range(RESAMPLES):
        sample = [rng.choice(group) for group in by_eps.values() for _ in group]
        # duplicate models get distinct keys so decision.py sees every draw
        dup_raw = {(k[0], f"{k[1]}#{i}"): raw[k] for i, k in enumerate(sample)}
        dup_res = {(k[0], f"{k[1]}#{i}"): rescale[k] for i, k in enumerate(sample)}
        draws.append(share(sorted(dup_raw), dup_raw, dup_res))
    draws.sort()
    low, high = draws[int(0.025 * RESAMPLES)], draws[int(0.975 * RESAMPLES) - 1]
    out = {"purpose": "exploratory, unregistered: a 95% interval for the share Delta / R_P",
           "method": "percentile bootstrap; models resampled with replacement within each epsilon, paired across conditions",
           "resamples": RESAMPLES, "seed": SEED, "share": point, "low": low, "high": high,
           "reproduces_registered_share": True}
    (HERE / "share_interval.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"share {point:.4f}  95% bootstrap interval [{low:.4f}, {high:.4f}]")


if __name__ == "__main__":
    main()
