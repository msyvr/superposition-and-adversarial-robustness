"""Independent arithmetic check of PR75's saved model-level values."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PIN = "d4d7bbe948d57116b545f0fb3517c1c02c441d0a"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, default=HERE.parents[2])
parser.add_argument("--work", type=Path, required=True)
args = parser.parse_args()
DATA = args.work.resolve() / "source"
DATA.mkdir(parents=True, exist_ok=True)
for name in (
    "set_c_values.csv",
    "set_c_outcomes.json",
    "set_c_readouts.json",
    "set_c_rescale.json",
):
    raw = subprocess.check_output(
        [
            "git",
            "-C",
            str(args.repo.resolve()),
            "show",
            f"{PIN}:scripts/set_c/week5_b3/{name}",
        ]
    )
    (DATA / name).write_bytes(raw)
rows = list(csv.DictReader((DATA / "set_c_values.csv").open(newline="")))
expected = json.loads((DATA / "set_c_outcomes.json").read_text())
meta = json.loads((DATA / "set_c_rescale.json").read_text())
assert {(r["group"], int(r["run"]), r["condition"]) for r in rows} == {
    (g, i, c)
    for g in ("robust", "non_robust")
    for i in range(3)
    for c in ("raw", "rescale", "standardize")
}


def values(group, condition, column):
    return np.array(
        [
            float(r[column])
            for r in sorted(rows, key=lambda r: int(r["run"]))
            if r["group"] == group and r["condition"] == condition
        ]
    )


def welch(a, b):
    a, b = np.asarray(a), np.asarray(b)
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    estimate = float(np.mean(a) - np.mean(b))
    half = t.ppf(0.975, df) * math.sqrt(va + vb)
    return {
        "estimate": estimate,
        "low": estimate - half,
        "high": estimate + half,
        "df": df,
    }


errors = []


def compare(a, b):
    for k in ("estimate", "low", "high", "df"):
        error = abs(a[k] - b[k])
        errors.append(error)
        assert math.isclose(a[k], b[k], rel_tol=1e-11, abs_tol=1e-11), (k, a[k], b[k])


rules = {}
for measure, column, condition in [
    ("count", "count", "raw"),
    ("topk", "topk_k16", "standardize"),
]:
    p = {g: values(g, condition, column) for g in ("robust", "non_robust")}
    v = {g: values(g, "rescale", column) for g in ("robust", "non_robust")}
    pn = {g: x / np.mean(p["non_robust"]) for g, x in p.items()}
    gn = {g: x / np.mean(v["non_robust"]) for g, x in v.items()}
    result = {
        "r_p": welch(pn["robust"], pn["non_robust"]),
        "r_g": welch(gn["robust"], gn["non_robust"]),
        "delta": welch(
            pn["robust"] - gn["robust"], pn["non_robust"] - gn["non_robust"]
        ),
    }
    for k, x in result.items():
        compare(x, expected["rule"][measure][k])
    rules[measure] = result
for entry in expected["table"]:
    a = values("robust", entry["condition"], entry["measure"])
    b = values("non_robust", entry["condition"], entry["measure"])
    compare(welch(a, b), entry["robust_minus_non_robust"])
    assert math.isclose(float(a.mean()), entry["robust_mean"], rel_tol=1e-12)
norms = {
    g: [m["mean_norm_clean"] for m in meta["models"] if m["group"] == g]
    for g in ("robust", "non_robust")
}
ratio = np.mean(norms["robust"]) / np.mean(norms["non_robust"])
assert math.isclose(ratio, expected["rule"]["count"]["norm_ratio"], rel_tol=1e-12)
assert math.isclose(
    np.mean(norms["robust"] + norms["non_robust"]),
    meta["reference_norms"]["layer4.1"]["clean"],
    rel_tol=1e-12,
)
for row in rows:
    assert int(row["training_seed"]) == 42 + int(row["run"])
    assert float(row["mean_norm_clean"]) == float(row["mean_norm_adversarial"])
    assert math.isclose(
        float(row["scale_clean"]) * float(row["mean_norm_clean"]),
        float(row["reference_norm_clean"]),
        rel_tol=1e-12,
    )
    if row["condition"] != "standardize":
        raw = next(
            r
            for r in rows
            if r["group"] == row["group"]
            and r["run"] == row["run"]
            and r["condition"] == "raw"
        )
        assert math.isclose(
            float(row["comparison"]), float(raw["comparison"]), rel_tol=1e-8
        )
readouts = json.loads((DATA / "set_c_readouts.json").read_text())
source = next(v for v in readouts.values() if isinstance(v, list) and len(v) == 6)
for group, summary in readouts["summary"].items():
    subset = [r for r in source if r["group"] == group]
    for k, summary_value in summary.items():
        a = [r[k] for r in subset]
        assert math.isclose(
            np.mean(a), summary_value["mean"], rel_tol=1e-12, abs_tol=1e-12
        )
        assert math.isclose(
            np.std(a, ddof=1), summary_value["sd"], rel_tol=1e-12, abs_tol=1e-12
        )
report = {
    "pr75_head": "d4d7bbe948d57116b545f0fb3517c1c02c441d0a",
    "independent_formula": "Welch-Satterthwaite intervals from scipy.stats.t, without calling decision.py",
    "interval_fields_checked": len(errors),
    "maximum_absolute_difference": max(errors),
    "rule_recalculation": rules,
    "norm_ratio": ratio,
    "readout_means_and_sd_match": True,
    "raw_rescaled_comparison_invariant": True,
    "limitations": [
        "Checks saved values and arithmetic, not an independent activation extraction or SAE fit.",
        "Non-robust k16 fits have recorded late instability; mentor review is needed before treating the TopK result as settled.",
    ],
    "source_sha256": {
        n: hashlib.sha256((DATA / n).read_bytes()).hexdigest()
        for n in (
            "set_c_values.csv",
            "set_c_outcomes.json",
            "set_c_readouts.json",
            "set_c_rescale.json",
        )
    },
}
(args.work / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
print(
    json.dumps(
        {
            k: v
            for k, v in report.items()
            if k not in ("source_sha256", "rule_recalculation")
        },
        indent=2,
    )
)
