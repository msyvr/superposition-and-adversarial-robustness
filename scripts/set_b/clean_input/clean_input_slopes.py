"""The effective count's slopes on clean inputs alone and on adversarial inputs alone (exploratory, unregistered).

Each model's registered count is the mean of its clean-input and adversarial-input counts, and each model's
adversarial inputs are attacked at its own training epsilon, so the input distribution changes with epsilon along
with the model. This script repeats the registered primary's computation (decision.activation_outcome, the five-run
set (b) models at layer4.1, raw against global rescale) on each input type separately. It reads only committed
per-model values and fits nothing:

    raw      scripts/set_b/week5_c4/c1_values_t4_ref.csv    (condition raw, groups t4 and adversarial)
    rescale  scripts/set_b/week5_c4/c1_values_t4x5_ref.csv  (the five-run global rescale)

The "count" rows reproduce the registered primary (scripts/set_b/week5_c5/c4_primary_t4x5_ref.json) and are
checked against it before the per-input-type rows are written.

    uv run python scripts/set_b/clean_input/clean_input_slopes.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from iuha import decision

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "scripts/set_b/week5_c4/c1_values_t4_ref.csv"
RESCALE = ROOT / "scripts/set_b/week5_c4/c1_values_t4x5_ref.csv"
PRIMARY = ROOT / "scripts/set_b/week5_c5/c4_primary_t4x5_ref.json"
COLUMNS = ("count", "count_clean", "count_adversarial")


def rows(path: Path, condition: str) -> dict[tuple[float, str], dict]:
    """{(epsilon, run): row} for the twenty set (b) models at layer4.1 in one condition."""
    with path.open(encoding="utf-8") as f:
        out = {(float(r["epsilon"]), r["run"]): r for r in csv.DictReader(f)
               if r["condition"] == condition and r["stage"] == "layer4.1" and r["group"] in ("t4", "adversarial")}
    if len(out) != 20:
        raise SystemExit(f"{path.name}: expected 20 models in condition {condition}, found {len(out)}")
    return out


def interval(iv) -> dict:
    return {"estimate": iv.estimate, "low": iv.low, "high": iv.high, "df": iv.df}


def main() -> None:
    raw, rescale = rows(RAW, "raw"), rows(RESCALE, "rescale")
    if raw.keys() != rescale.keys():
        raise SystemExit("the raw and rescale files list different models")
    keys = sorted(raw)
    eps = [k[0] for k in keys]
    clean_norms = [float(raw[k]["mean_norm_clean"]) for k in keys]
    results = {}
    for col in COLUMNS:
        p = [float(raw[k][col]) for k in keys]
        g = [float(rescale[k][col]) for k in keys]
        r = decision.activation_outcome(p, g, eps, decision.PUBLISHED_SIGN["count"], clean_norms)
        results[col] = {"r_p": interval(r.r_p), "r_g": interval(r.r_g), "delta": interval(r.delta),
                        "share": r.share, "outcome": r.outcome, "models": len(keys)}
    registered = json.loads(PRIMARY.read_text(encoding="utf-8"))["measures"]["count"]
    for name in ("r_p", "r_g", "delta"):
        for end in ("estimate", "low", "high"):
            if not math.isclose(results["count"][name][end], registered[name][end], rel_tol=1e-9, abs_tol=1e-9):
                raise SystemExit(f"the count's {name}.{end} does not reproduce the registered primary")
    out = {"purpose": "exploratory, unregistered: the count's slopes by input type", "sources": {
        "raw": str(RAW.relative_to(ROOT)), "rescale": str(RESCALE.relative_to(ROOT)),
        "registered_primary": str(PRIMARY.relative_to(ROOT))}, "reproduces_registered_primary": True,
        "results": results}
    (HERE / "clean_input_slopes.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    lines = ["| Input type | R_P (raw) | R_G (rescale) | Δ | Share Δ/R_P |", "|---|---|---|---|---|"]
    for col, label in zip(COLUMNS, ("Both (registered)", "Clean only", "Adversarial only")):
        r = results[col]
        f = lambda iv: f"{iv['estimate']:+.1f} [{iv['low']:+.1f}, {iv['high']:+.1f}]"
        lines.append(f"| {label} | {f(r['r_p'])} | {f(r['r_g'])} | {f(r['delta'])} | {r['share']:.3f} |")
    (HERE / "clean_input_slopes.md").write_text(
        "# The count's slopes by input type (exploratory)\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
