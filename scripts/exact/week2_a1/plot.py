"""Plot only the saved Week 2 A1 entries; no additional sweep."""

import argparse
import json
from pathlib import Path

import matplotlib

from iuha.config import ROOT, load

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=ROOT / "results" / "week2_a1")
args = ap.parse_args()
r = json.loads((args.out / "results.json").read_text())
assert r["settings"] == load()["exact"]["week2_a1"]
cases = r["pentagon"]["cases"]
colors = {
    "base": "#333333",
    "scale": "#a03c32",
    "rotation": "#235789",
    "drop": "#3d806a",
}
fig, axes = plt.subplots(1, 3, figsize=(14, 4.1), constrained_layout=True)
for key, row in cases.items():
    w = np.array(row["weights"])
    axes[0].scatter(w[0], w[1], label=key, color=colors[key], s=32)
    if key in ("base", "rotation"):
        axes[0].plot(
            *np.column_stack([w, w[:, 0]]), color=colors[key], lw=0.8, alpha=0.7
        )
    axes[1].plot(
        [x["multiplier"] for x in row["errors"]],
        [x["risk"] for x in row["errors"]],
        "-o",
        label=key,
        color=colors[key],
        ms=4,
    )
names = ["FPD", "Squared-dot", "Fixed-energy", "Mean M"]
fields = [
    "fpd",
    "squared_dot_interference",
    "fixed_energy_interference",
    "cosine_mean_over_base_stored_retained",
]
for j, key in enumerate(["scale", "rotation", "drop"]):
    vals = [cases[key][f] / cases["base"][f] for f in fields]
    axes[2].bar(
        np.arange(4) + (j - 1) * 0.24, vals, width=0.24, label=key, color=colors[key]
    )
axes[0].set(
    title="Specified fixed codes",
    xlabel="Code coordinate 1",
    ylabel="Code coordinate 2",
    aspect="equal",
)
axes[0].axhline(0, color=".8", lw=0.6)
axes[0].axvline(0, color=".8", lw=0.6)
axes[0].legend(fontsize=8)
axes[1].set(
    title="Exact 32-state detection error",
    xlabel=r"Noise multiplier $\sigma/E\|W_{base}b\|$",
    ylabel="Expected sum of five concept errors",
)
axes[1].legend(fontsize=8)
axes[2].set(
    title="Readout / base readout",
    xticks=np.arange(4),
    xticklabels=names,
    ylabel="Ratio",
)
axes[2].axhline(1, color=".4", ls="--", lw=0.8)
axes[2].legend(fontsize=8)
fig.suptitle(
    "Week 2 A1: p=0.2 fixed; common absolute code noise; no SAE fit or training",
    fontsize=12,
)
fig.savefig(args.out / "constructed_pentagon.png", dpi=180)
plt.close(fig)

if "cases" in r["toy"]:
    cases = r["toy"]["cases"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for key, row in cases.items():
        axes[0].errorbar(
            [x["multiplier"] for x in row["errors"]],
            [x["risk"] for x in row["errors"]],
            yerr=[1.96 * x["monte_carlo_se"] for x in row["errors"]],
            fmt="-o",
            label=key,
            color=colors[key],
            ms=4,
            capsize=3,
        )
    for j, key in enumerate(["scale", "rotation", "drop"]):
        vals = [cases[key][f] / cases["base"][f] for f in fields]
        axes[1].bar(
            np.arange(4) + (j - 1) * 0.24,
            vals,
            width=0.24,
            label=key,
            color=colors[key],
        )
    axes[0].set(
        title="Same 100,000 samples and noise draws",
        xlabel=r"Noise multiplier $\sigma/c_{base}$",
        ylabel="Expected sum of 100 concept errors",
    )
    axes[0].legend(fontsize=8)
    axes[1].set(
        title="Readout / base readout",
        xticks=np.arange(4),
        xticklabels=names,
        ylabel="Ratio",
    )
    axes[1].axhline(1, color=".4", ls="--", lw=0.8)
    axes[1].legend(fontsize=8)
    fig.suptitle(
        "B1 standard S=0.9, restart 1: uniform active amplitudes; midpoint presence detector",
        fontsize=11,
    )
    fig.savefig(args.out / "constructed_trained_toy.png", dpi=180)
    plt.close(fig)
