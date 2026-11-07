"""Replay the twelve-model A8 C4 sensitivity and compare the registered count row."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("work", type=Path)
parser.add_argument("reference", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
records = json.loads((args.work / "a8_full_models.json").read_text(encoding="utf-8"))
summary = json.loads((args.work / "a8_full_c4.json").read_text(encoding="utf-8"))
reference = json.loads(args.reference.read_text(encoding="utf-8"))["measures"]["count"]
expected = {(e, r) for e in (0, .01, .02, .03) for r in range(3)}
assert len(records) == 12 and {(r["epsilon"], r["run"]) for r in records} == expected
execution = records[0]["execution"]
norm_differences = {"clean": [], "adversarial": []}
for r in records:
    assert r["execution"] == execution
    assert not execution["allow_tf32_matmul"] and not execution["allow_tf32_cudnn"]
    for condition in ("raw", "rescale"):
        outcome = r["outcomes"][condition]
        fits = outcome["fits"]
        assert len(fits) == 4 and all(f["ae_config"]["l1_lambda"] == 0.4 for f in fits)
        for label in ("clean", "adversarial"):
            paired = [f["count"] for f in fits if f["input"] == label]
            assert len(paired) == 2
            np.testing.assert_allclose(np.mean(paired), outcome["input_means"][label], rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.mean(list(outcome["input_means"].values())), outcome["count"],
                                   rtol=0, atol=1e-12)
    for label, differences in norm_differences.items():
        differences.append(r["regenerated_mean_norm"][label] - r[f"c1_{label}_mean_norm"])

epsilon = np.array([r["epsilon"] for r in records])
np.testing.assert_equal(np.sort(epsilon), np.sort(reference["epsilons"]))
raw, rescaled = (np.array([r["outcomes"][k]["count"] for r in records]) for k in ("raw","rescale"))
raw /= raw[epsilon == 0].mean()
rescaled /= rescaled[epsilon == 0].mean()
np.testing.assert_allclose(raw, summary["raw_normalized"], rtol=0, atol=1e-12)
np.testing.assert_allclose(rescaled, summary["rescaled_normalized"], rtol=0, atol=1e-12)
for name, ys in (("r_p", raw), ("r_g", rescaled), ("delta", raw-rescaled)):
    fit = stats.linregress(epsilon, ys)
    half = stats.t.ppf(.975, len(epsilon)-2) * fit.stderr
    rec = summary[name]
    np.testing.assert_allclose([fit.slope, fit.slope-half, fit.slope+half],
                               [rec["estimate"], rec["low"], rec["high"]], rtol=1e-10, atol=1e-10)

args.out.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, constrained_layout=True)
for ax, label, xs, a, b in (
    (axes[0], "Code penalty 0.1 (registered)", reference["epsilons"],
     reference["p_normalized"], reference["g_normalized"]),
    (axes[1], "Code penalty 0.4 (sensitivity)", epsilon, raw, rescaled),
):
    for ys, condition in ((a, "Raw"), (b, "Global rescale")):
        fit = stats.linregress(xs, ys)
        dots = ax.scatter(xs, ys, label=condition, alpha=.8)
        x = np.array([min(xs), max(xs)])
        ax.plot(x, fit.intercept+fit.slope*x, color=dots.get_facecolor()[0], alpha=.7)
    ax.set(title=label, xlabel="Training epsilon", xticks=[0,.01,.02,.03])
    ax.legend()
axes[0].set_ylabel("Count / mean at epsilon = 0")
fig.savefig(args.out / "a8_penalty_sensitivity.png", dpi=180)
plt.close(fig)
report = {
    "models":12, "fits":96, "execution":execution,
    "max_abs_regenerated_norm_difference": {k:max(map(abs,v)) for k,v in norm_differences.items()},
    "registered_count":{k:reference[k] for k in ("r_p","r_g","delta","outcome","share")},
    "sensitivity_count":{k:summary[k] for k in ("r_p","r_g","delta","outcome","share")},
}
(args.out / "independent_verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
print(json.dumps(report,indent=2))
