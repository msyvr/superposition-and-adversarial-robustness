"""Plot the saved late-decline diagnostic, not a finalized measure outcome."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
report = json.loads((HERE / "verification.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.3), layout="constrained")
for ax, (condition, record) in zip(axes, report["late_decline"].items(), strict=True):
    for epsilon, values in record["decline_by_epsilon"].items():
        ax.scatter(
            [int(epsilon)] * len(values), 100 * np.array(values), color="#24628c", s=25
        )
    x = [int(e) for e in record["decline_by_epsilon"]]
    ax.plot(
        x,
        [100 * np.mean(v) for v in record["decline_by_epsilon"].values()],
        color="#24628c",
        alpha=0.65,
    )
    ax.set(
        title=condition,
        xlabel="ImageNet training radius (L2)",
        ylabel="Loss decline, epochs 41–50 (%)",
        xticks=x,
    )
    ax.text(
        0.98,
        0.04,
        f"range / seed spread = {record['epsilon_range_over_seed_spread']:.2f}\n"
        f"existing reference = {record['set_b_trigger_reference']:.1f}",
        transform=ax.transAxes,
        fontsize=9,
        ha="right",
    )
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(HERE / "resnet18_late_decline.png", dpi=180)
plt.close(fig)
