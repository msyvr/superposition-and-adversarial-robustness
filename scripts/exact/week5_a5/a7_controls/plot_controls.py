"""Plot verified saved statistics; no inference, fitting, or network access."""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from replay import GROUPS, replay, verify_published

CAPTION = (
    "Each dot is one trained model; bars are five-model means. The vertical axis "
    "is the arithmetic mean of clean and adversarial mean-energy fractions, not "
    "a pooled fraction. All saved C1 statistics used the same image fingerprint, "
    "160,000 layer4.1 rows, A100 measurement platform, and TF32 off. Horizontal "
    "labels identify training platforms. No confidence intervals or causal GPU "
    "interpretation are claimed. Replaying saved channel moments is offline; "
    "it does not reproduce raw activations or the RTX3050 A5 attack samples."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from pathlib import Path

    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows, summary = replay()
    verify_published(rows, summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    colors = ("#235789", "#42a5a0", "#e3a132", "#ac5b86", "#6357a1")
    fig, ax = plt.subplots(figsize=(8, 4.7))
    for i, group in enumerate(GROUPS):
        models = sorted((r for r in rows if r["group"] == group), key=lambda r: r["seed"])
        for j, row in enumerate(models):
            ax.scatter(i + (j-2)*.065, row["share_mean"], color=colors[j], s=55, zorder=3)
        mean = summary["group_mean_fraction"][group]
        ax.hlines(mean, i-.24, i+.24, colors="#202b36", linewidth=2)
        ax.text(i, mean+.025, f"{mean:.5f}", ha="center", fontsize=11)
    ax.set_xticks(range(3), ["Standard\nT4-trained", "Standard\nNCSA-trained",
                            r"Adversarial $\epsilon=0.01$"+"\nNCSA-trained"])
    ax.set_ylabel("Mean-energy share (fraction)")
    ax.set_ylim(0, .55)
    ax.set_xlim(-.5, 2.5)
    ax.set_title("The mean-energy jump persists with matched NCSA controls")
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], marker="o", linestyle="none", color=c, label=str(s))
               for c, s in zip(colors, range(42, 47), strict=True)]
    ax.legend(handles=handles, title="Training seed", ncols=5, frameon=False,
              loc="upper center", bbox_to_anchor=(.5, -.19))
    fig.subplots_adjust(bottom=.27, left=.11, right=.98, top=.88)
    for extension in ("png", "pdf"):
        fig.savefig(args.output_dir / f"mean_energy_controls.{extension}", dpi=180)
    plt.close(fig)
    (args.output_dir / "figure_caption.txt").write_text(CAPTION+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
