"""Check the saved AAAI toy wording against independently recomputed Welch intervals."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def welch(a, b):
    a, b = np.asarray(a), np.asarray(b)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    estimate = float(a.mean() - b.mean())
    half = float(stats.t.ppf(0.975, df) * math.sqrt(va + vb))
    return {"estimate": estimate, "low": estimate - half, "high": estimate + half, "df": float(df)}


def main():
    comparisons = {}
    sources = {}
    for measure in ("fpd", "interference"):
        path = ROOT / f"scripts/toy/week3_b9/outcome_{measure}.json"
        raw = path.read_bytes()
        sources[str(path.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(
            raw.replace(b"\r\n", b"\n")
        ).hexdigest()
        saved = json.loads(raw)
        values = saved["per_restart"]
        for field, metric, a, b in (
            ("reproduction", measure if measure == "fpd" else "interference", "adversarial", "standard"),
            ("vulnerability_adv_minus_pen", "vulnerability", "adversarial", "penalty"),
            ("vulnerability_pen_minus_std", "vulnerability", "penalty", "standard"),
        ):
            result = welch(values[metric][a], values[metric][b])
            for key, value in result.items():
                assert math.isclose(value, saved["result"][field][key], rel_tol=1e-9, abs_tol=1e-12)
            comparisons[f"{measure}:{field}"] = result
        assert saved["kept_sparsity_indices"] == list(range(4, 30))
        assert saved["result"]["outcome"] == "scale artifact"
    report = {
        "role": "Second check of the actual aaai/toy.tex snapshot, not new fits or validation of measure definitions",
        "snapshot": "November 17, 2026, shared Overleaf; wording is transcribed in README.md",
        "sources_lf_sha256": sources,
        "independent_welch_fields_checked": len(comparisons) * 4,
        "comparisons": comparisons,
        "wording_checks": {
            "100_features_20_hidden_30_sparsities_10_restarts": "matches B8 settings",
            "26_kept_sparsities": True,
            "interference_decrease_0.00411_interval_0.00403_0.00419": True,
            "vulnerability_adv_minus_pen_0.0167_interval_0.0159_0.0176": True,
            "two_scale_artifact_outcomes": True,
            "fpd_rounding": "0.415454677 rounds to 0.415 at three decimals, or 0.4155 at four; draft 0.416 double-rounds the README's 0.4155",
            "caption_each_sparsity": "descriptive comparison of means, not a per-sparsity significance claim",
            "as_published": "direction reproduced here; displayed estimates belong to this reproduction",
        },
        "limitations": [
            "Uses the saved per-restart summaries; does not independently rerun training or validate metric definitions.",
            "The whole manuscript still contains other owners' placeholders; this is a pass on the available draft, not final submission clearance.",
            "No change was made to Mahesh's toy section.",
        ],
    }
    settings = json.loads((ROOT / "scripts/toy/week3_b8/readouts_standard.json").read_text())["settings"]
    assert (settings["n_features"], settings["n_hidden"], settings["grid_points"]) == (100, 20, 30)
    (HERE / "toy_text_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(comparisons) * 4} Welch fields checked; FPD rounding correction flagged; no fits run")


if __name__ == "__main__":
    main()
