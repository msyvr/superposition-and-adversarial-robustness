"""Compute the registered C1 count–comparison rank agreement at layer4.1."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import rankdata, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / "scripts/set_b/week4_c1/c1_values_t4_ref.csv"
SOURCE_COMMIT = "40c0d5f"
CONDITIONS = ("raw", "rescale", "standardize")
EPSILONS = (0.0, 0.01, 0.02, 0.03)


def main():
    with SOURCE.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle)
                if row["reference"] == "t4" and row["stage"] == "layer4.1"]
    expected = {(epsilon, run) for epsilon in EPSILONS for run in range(3)}
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    results = {}
    for axis, condition in zip(axes, CONDITIONS, strict=True):
        group = [row for row in rows if row["condition"] == condition]
        keys = {(float(row["epsilon"]), int(row["run"])) for row in group}
        if keys != expected or len(group) != len(expected):
            raise ValueError(f"Incomplete or duplicated model grid: {condition}")
        points = []
        for row in group:
            count, comparison = float(row["count"]), float(row["comparison"])
            for field, value in (("count", count), ("comparison", comparison)):
                mean = (float(row[f"{field}_clean"]) + float(row[f"{field}_adversarial"])) / 2
                if not np.isclose(value, mean, rtol=0, atol=1e-10):
                    raise ValueError(f"C1 model mean does not replay: {field}")
            points.append({"epsilon": float(row["epsilon"]), "run": int(row["run"]),
                           "count": count, "comparison": comparison})
        x = np.array([p["comparison"] for p in points])
        y = np.array([p["count"] for p in points])
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"Nonfinite C1 values: {condition}")
        rho = float(spearmanr(x, y).statistic)
        if not np.isclose(rho, np.corrcoef(rankdata(x), rankdata(y))[0, 1], atol=1e-12, rtol=0):
            raise ValueError(f"Rank correlation did not replay: {condition}")
        results[condition] = {"n_models": len(points), "spearman_rho": rho, "points": points}
        for epsilon in EPSILONS:
            subset = [p for p in points if p["epsilon"] == epsilon]
            axis.scatter([p["comparison"] for p in subset], [p["count"] for p in subset],
                         label=f"ε = {epsilon:g}")
        axis.set(title=f"{condition.title()}   ρ = {rho:.3f}", xlabel="Comparison statistic",
                 ylabel="SAE effective count")
    axes[0].legend(fontsize=8)
    figure.savefig(HERE / "agreement.png", dpi=180)
    plt.close(figure)
    report = {"source_commit": SOURCE_COMMIT, "source_path": "scripts/set_b/week4_c1/c1_values_t4_ref.csv",
              "source_sha256_lf": hashlib.sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
              "stage": "layer4.1", "reference": "t4", "conditions": results}
    (HERE / "agreement.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({name: value["spearman_rho"] for name, value in results.items()})


if __name__ == "__main__":
    main()
