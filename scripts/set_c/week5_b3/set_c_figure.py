"""Week 5 B5: set (c)'s figure. Robust against non-robust training data, per measure and condition.

Written by team iuha (Track B). Reads set_c_values.csv and set_c_outcomes.json (no GPU, no token) and writes
set_c_comparison.png: one panel per measure (the count, the comparison statistic, the TopK error at k = 16), each
model's value divided by the non-robust group's mean in that condition, so 1 is the non-robust mean. Every model is
drawn (three seeds per group), with the group mean as a bar.

  uv run --with matplotlib python scripts/set_c/week5_b3/set_c_figure.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import set_c_outcomes as sco

PANELS = (("count", "Count", ("raw", "rescale", "standardize")),
          ("comparison", "Comparison statistic", ("raw", "rescale", "standardize")),
          ("topk_k16", "TopK error, k = 16", ("standardize", "rescale")))
COLORS = {"robust": "#1f77b4", "non_robust": "#d95f02"}
LABELS = {"robust": "robust_CIFAR", "non_robust": "non_robust_CIFAR"}


def normalized(rows: list[dict], column: str, condition: str) -> dict:
    """{group: the three models' values over the non-robust group's mean} for one measure and condition."""
    values = sco.by_group(rows, column, condition)
    mean = sum(values["non_robust"]) / len(values["non_robust"])
    return {group: [v / mean for v in vs] for group, vs in values.items()}


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sco.read_values(HERE / "set_c_values.csv")
    outcomes = json.loads((HERE / "set_c_outcomes.json").read_text(encoding="utf-8"))["rule"]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 3.6), sharey=True)
    for ax, (column, title, conditions) in zip(axes, PANELS, strict=True):
        for i, condition in enumerate(conditions):
            for offset, group in ((-0.18, "robust"), (0.18, "non_robust")):
                ys = normalized(rows, column, condition)[group]
                ax.bar(i + offset, sum(ys) / len(ys), width=0.32, color=COLORS[group], alpha=0.35,
                       label=LABELS[group] if i == 0 else None)
                ax.scatter([i + offset + d for d in (-0.07, 0.0, 0.07)], ys, color=COLORS[group], s=22, zorder=3)
        ax.axhline(1.0, color="0.4", linewidth=0.8, linestyle="--")
        ax.set_xticks(range(len(conditions)), conditions)
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("value / non-robust group's mean")
    axes[0].legend(frameon=False, fontsize=8, title="training data", title_fontsize=8)
    topk = outcomes["topk"]["outcome"]
    fig.suptitle(f"Set (c), layer4.1: three seeds per group. TopK error's outcome: {topk}; the count has none.",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "set_c_comparison.png", dpi=200)


if __name__ == "__main__":
    main()
