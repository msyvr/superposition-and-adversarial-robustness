"""The short paper's Figure 2: the two paths by which adversarial training can change a superposition measure.

A schematic, with no data: adversarial training changes overall scale (the weight norm in the toy, the global mean
activation norm in the ResNets), to which each measure responds by construction, and may change a measure in ways that
persist under the scale control. The scale control matches overall scale, so a change that persists under it is not
explained by overall scale; feature-sharing geometry is one possible source, which this control does not test.

Writes paper-figures/scale_paths_diagram.pdf (and a .png beside it).

Run from the repository root:
    MPLBACKEND=Agg uv run --with matplotlib python scripts/paper/scale_paths_diagram.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["pdf.fonttype"] = 42  # TrueType; the AAAI-27 kit rejects Type 3 fonts

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper-figures"

BLUE, ORANGE = "#2a78d6", "#eb6834"  # path persisting under the control, scale path (same categorical pair as the other figures)
INK, MUTED, CONTROL = "#222222", "#666666", "#8a8a8a"


def box(ax, x, y, w, h, text, edge):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                                linewidth=1.2, edgecolor=edge, facecolor="white", zorder=2, clip_on=False))
    ax.text(x, y, text, ha="center", va="center", fontsize=6.6, color=INK, zorder=3, linespacing=1.15)


def arrow(ax, start, end, color):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, linewidth=1.4, color=color,
                                 shrinkA=0, shrinkB=0, zorder=1))


def main():
    # The axes fill the figure, with a margin inside the drawing limits, so no box border meets the page edge.
    fig = plt.figure(figsize=(3.3, 1.6))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(-0.12, 3.5)
    ax.set_ylim(-0.06, 1.68)
    ax.axis("off")

    box(ax, 0.42, 0.78, 0.8, 0.42, "Adversarial\ntraining", INK)
    box(ax, 1.62, 1.18, 1.14, 0.5, "Weight norm (toy) or\nmean activation\nnorm (ResNets)", ORANGE)
    box(ax, 1.62, 0.36, 1.14, 0.5, "Effects that\npersist under the\nscale control", BLUE)
    box(ax, 2.92, 0.78, 0.92, 0.42, "Superposition\nmeasure", INK)

    arrow(ax, (0.83, 0.9), (1.04, 1.12), ORANGE)
    arrow(ax, (0.83, 0.66), (1.04, 0.44), BLUE)
    arrow(ax, (2.20, 1.12), (2.45, 0.9), ORANGE)
    arrow(ax, (2.20, 0.44), (2.45, 0.66), BLUE)

    # the scale control: a dashed outline around the scale box, labeled above it
    ax.add_patch(FancyBboxPatch((1.62 - 0.64, 1.18 - 0.3), 1.28, 0.6, boxstyle="round,pad=0.02,rounding_size=0.05",
                                linewidth=1.0, linestyle=(0, (3, 2)), edgecolor=CONTROL, facecolor="none", zorder=1,
                                clip_on=False))
    ax.text(1.62, 1.585, "matched by the scale control", ha="center", va="center", fontsize=6.4, color=MUTED,
            style="italic")

    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "scale_paths_diagram.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / "scale_paths_diagram.png", dpi=250)
    plt.close(fig)
    print(f"wrote {OUT / 'scale_paths_diagram.pdf'} and .png")


if __name__ == "__main__":
    main()
