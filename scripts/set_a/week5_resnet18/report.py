"""Classify the saved series after the dated chronology record and no-refit review."""

import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from iuha import decision

RECORD_COMMIT = "d83419f2438c1c6ad771cb5b7faae49b2e4cb65e"
record = subprocess.check_output(
    ["git", "-C", str(ROOT), "show", f"{RECORD_COMMIT}:docs/prereg.md"], text=True
)
assert "November 16, 2026: ImageNet ResNet-18 series" in record
assert "No 150-epoch refit is required" in record
EPS = [0, 1, 3, 5]
data = {
    e: {
        p.stem: json.loads(p.read_text())
        for p in sorted((HERE / "records" / f"eps_{e}/layer4").glob("*.json"))
    }
    for e in EPS
}
norms = [data[e]["stats"]["clean"]["mean_norm"] for e in EPS]
values = {
    f"count_{c}": [data[e][f"count_{c}"]["count"] for e in EPS]
    for c in ("raw", "rescale", "standardize")
}
for condition in ("standardize", "rescale"):
    for k in (8, 16, 32):
        values[f"topk_{condition}_k{k}"] = [
            data[e][f"topk_{condition}"]["error"][str(k)] for e in EPS
        ]

results = {}
for name, p, g in (
    ("count", "count_raw", "count_rescale"),
    ("topk", "topk_standardize_k16", "topk_rescale_k16"),
):
    result = decision.activation_outcome(
        values[p], values[g], EPS, decision.PUBLISHED_SIGN[name], norms
    )
    # Independent regression arithmetic validates the report, without changing the decision rule.
    pn = np.asarray(values[p]) / values[p][0]
    gn = np.asarray(values[g]) / values[g][0]
    for y, interval in ((pn, result.r_p), (gn, result.r_g), (pn - gn, result.delta)):
        regression = stats.linregress(EPS, y)
        half = stats.t.ppf(0.975, 2) * regression.stderr
        assert math.isclose(
            regression.slope, interval.estimate, rel_tol=1e-10, abs_tol=1e-12
        )
        assert math.isclose(
            regression.slope - half, interval.low, rel_tol=1e-10, abs_tol=1e-12
        )
        assert math.isclose(
            regression.slope + half, interval.high, rel_tol=1e-10, abs_tol=1e-12
        )
    results[name] = {
        "p": p,
        "g": g,
        "published_sign": decision.PUBLISHED_SIGN[name],
        **asdict(result),
    }

diagnostic = json.loads((HERE / "verification.json").read_text())["late_decline"]
report = {
    "architecture": "resnet18",
    "stage": "layer4",
    "epsilons": EPS,
    "role": "preliminary within-series trend; one pretrained network per epsilon",
    "dated_record_commit": RECORD_COMMIT,
    "convergence_decision": {
        "mentor": "Monica",
        "date": "November 15, 2026",
        "refit_required": False,
        "reason": "Endpoint loss declines are nearly equal; the range/seed-spread flag is driven by epsilon1 and small seed spread.",
        "values_seen_when_decided": True,
    },
    "cross_series_sign_difference_rule": "not yet fixed; this report makes no formal cross-series sign-difference call",
    "top1_accuracy": [data[e]["stats"]["top1_accuracy"] for e in EPS],
    "mean_norms": norms,
    "values": values,
    "outcomes": results,
    "late_decline": diagnostic,
    "independent_scipy_regression_check": True,
}
(HERE / "outcome.json").write_text(json.dumps(report, indent=2) + "\n")


def interval(d):
    return f"{d['estimate']:+.5f} [{d['low']:+.5f}, {d['high']:+.5f}]"


lines = [
    "# ImageNet ResNet-18: preliminary within-series classification",
    "",
    "One pretrained model per radius; SAE seeds are not independent network-training replicates. The t intervals describe a four-point trend (2 residual degrees of freedom), not seed-to-seed network uncertainty.",
    "",
    "| Measure | R_P | R_G | Delta | Outcome |",
    "| --- | --- | --- | --- | --- |",
]
for name, r in results.items():
    lines.append(
        f"| {name} | {interval(r['r_p'])} | {interval(r['r_g'])} | {interval(r['delta'])} | {r['outcome']} |"
    )
lines += [
    "",
    "| L2 radius | Clean accuracy (%) | Mean norm | Count raw | Count rescale | TopK standardized k16 | TopK rescale k16 |",
    "| --- | --- | --- | --- | --- | --- | --- |",
]
for i, e in enumerate(EPS):
    lines.append(
        f"| {e} | {report['top1_accuracy'][i]:.2f} | {norms[i]:.4f} | {values['count_raw'][i]:.3f} | "
        f"{values['count_rescale'][i]:.3f} | {values['topk_standardize_k16'][i]:.5f} | {values['topk_rescale_k16'][i]:.5f} |"
    )
lines += [
    "",
    "## Convergence and chronology",
    "",
    f"The dated section was committed and pushed at `{RECORD_COMMIT}` before this classification. It records the November 7 capacity prediction and that these measurements precede the formal cross-series sign-difference rule.",
    "",
    "Monica's November 15 no-refit decision used the diagnostic after the TopK values had been seen. The endpoint declines are nearly equal. The rescaled range/seed-spread flag remains visible below; it does not represent an outstanding refit instruction after this review.",
    "",
    "| Condition | Epsilon0 mean decline | Epsilon5 mean decline | Range/seed spread | Set(b) reference |",
    "| --- | --- | --- | --- | --- |",
]
for condition, d in diagnostic.items():
    a = np.mean(d["decline_by_epsilon"]["0"])
    b = np.mean(d["decline_by_epsilon"]["5"])
    lines.append(
        f"| {condition} | {a:.6f} | {b:.6f} | {d['epsilon_range_over_seed_spread']:.3f} | {d['set_b_trigger_reference']:.3f} |"
    )
lines += [
    "",
    "![Convergence diagnostic](resnet18_late_decline.png)",
    "",
    "No new fit was run. The no-refit reasoning is an inference, not an observed longer-fit result. GPU provenance and the saved-record checks are retained beside this report. No formal capacity-comparison outcome is assigned before the cross-series rule is fixed.",
]
(HERE / "outcome.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
