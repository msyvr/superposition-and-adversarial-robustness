"""Independently replay the saved mean-removal summary."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("work", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--runs-per-epsilon", type=int, choices=(3, 5), default=3)
args = parser.parse_args()
records = json.loads((args.work / "mean_removed_counts.json").read_text(encoding="utf-8"))
summary = json.loads((args.work / "mean_removed_slopes.json").read_text(encoding="utf-8"))
expected = {(e, r) for e in (0, .01, .02, .03) for r in range(args.runs_per_epsilon)}
assert len(records) == len(expected) and {(r["epsilon"], r["run"]) for r in records} == expected
signatures = {"initial": records[0]["execution"]}
if args.runs_per_epsilon == 5:
    signatures["X2"] = next(r["execution"] for r in records if r["run"] >= 3)
    for key in signatures["initial"].keys() - {"commit", "hf_revision"}:
        assert signatures["initial"][key] == signatures["X2"][key], key
for r in records:
    signature = signatures["X2" if r["run"] >= 3 else "initial"]
    assert r["execution"] == signature and len(r["mean_removed_count"]["fits"]) == 4
    assert not signature["allow_tf32_matmul"] and not signature["allow_tf32_cudnn"]
    means = [
        np.mean([f["count"] for f in r["mean_removed_count"]["fits"] if f["input"] == label])
        for label in ("clean", "adversarial")
    ]
    assert np.isclose(np.mean(means), r["mean_removed_count"]["count"], rtol=0, atol=1e-12)
    shares = r["mean_energy_share"]
    assert 0 <= shares["clean"] <= 1 and 0 <= shares["adversarial"] <= 1
    assert np.isclose((shares["clean"]+shares["adversarial"])/2, shares["mean"], rtol=0, atol=1e-12)

eps = np.array([r["epsilon"] for r in records])
raw = np.array([r["c1_raw_count"]["count"] for r in records])
centered = np.array([r["mean_removed_count"]["count"] for r in records])
share = np.array([r["mean_energy_share"]["mean"] for r in records])
raw /= raw[eps == 0].mean()
centered /= centered[eps == 0].mean()
checked = {}
for key, ys in (("raw_normalized", raw), ("centered_normalized", centered),
                ("paired_centered_minus_raw", centered-raw), ("mean_energy_share", share)):
    fit = stats.linregress(eps, ys)
    df = len(eps) - 2
    half = stats.t.ppf(.975, df) * fit.stderr
    vals = (fit.slope, fit.slope - half, fit.slope + half)
    rec = summary[key]
    assert rec["df"] == df
    np.testing.assert_allclose(vals, [rec["estimate"], rec["low"], rec["high"]], rtol=1e-10, atol=1e-10)
    checked[key] = rec

args.out.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
for ax, ys, label in (
    (axes[0], raw, "Raw"),
    (axes[0], centered, "Mean removed"),
    (axes[1], share, "Model mean share"),
):
    line = stats.linregress(eps, ys)
    marks = ax.scatter(eps, ys, label=label, alpha=.8)
    x = np.array([eps.min(), eps.max()])
    ax.plot(x, line.intercept + line.slope*x, color=marks.get_facecolor()[0], alpha=.7)
for ax in axes:
    ax.set(xlabel="Training epsilon", xticks=[0,.01,.02,.03])
axes[0].set(ylabel="Count / mean at epsilon = 0")
axes[0].legend()
axes[1].set(ylabel="Mean-energy share")
fig.savefig(args.out / "mean_removed_slopes.png", dpi=180)
plt.close(fig)
execution = signatures if args.runs_per_epsilon == 5 else signatures["initial"]
report = {"models": len(records), "fits": 4 * len(records), "execution": execution,
          "independent_slope_replay": checked}
(args.out / "independent_verification.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
print(json.dumps(report, indent=2))
