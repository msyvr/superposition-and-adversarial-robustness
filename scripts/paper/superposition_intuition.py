"""The short paper's Figure 1, its opening figure: why superposition is held to make a network vulnerable.

A schematic, with no data. Left: two features, each with its own dimension; a small perturbation aligned with one
feature changes only that feature's readout. Right: five features sharing two dimensions (superposition); the same
perturbation also changes the readouts of the overlapping features, by the cosine between their directions.

Writes paper-figures/superposition_intuition.pdf (and a .png beside it).

Run from the repository root:
    MPLBACKEND=Agg uv run --with matplotlib python scripts/paper/superposition_intuition.py
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

plt.rcParams["pdf.fonttype"] = 42  # TrueType; the AAAI-27 kit rejects Type 3 fonts

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper-figures"

BLUE, ORANGE = "#2a78d6", "#eb6834"  # features, perturbation (same categorical pair as the other figures)
INK, MUTED, FAINT = "#222222", "#666666", "#dddddd"


def vector(ax, end, color, width=1.5, start=(0.0, 0.0), style="-|>", scale=9, zorder=2):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=scale, linewidth=width, color=color,
                                 shrinkA=0, shrinkB=0, zorder=zorder, clip_on=False))


def panel(ax, directions, title, note):
    ax.set_aspect("equal")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.2, 1.5)
    ax.axis("off")
    ax.axhline(0, color=FAINT, linewidth=0.7, zorder=0)
    ax.axvline(0, color=FAINT, linewidth=0.7, zorder=0)
    for x, y in directions:
        vector(ax, (x, y), BLUE)
    # the perturbation: small, aligned with the first feature, drawn from that feature's tip
    fx, fy = directions[0]
    vector(ax, (fx * 1.38, fy * 1.38), ORANGE, width=1.8, start=(fx, fy), scale=8, zorder=3)
    ax.text(fx * 1.38 + 0.12, fy * 1.38 - 0.02, r"$\delta$", color=ORANGE, fontsize=8, va="center")
    ax.set_title(title, fontsize=7, color=INK, pad=2)
    ax.text(0, -1.12, note, ha="center", va="center", fontsize=6.3, color=MUTED, linespacing=1.15)


def main():
    two = [(0.0, 1.0), (1.0, 0.0)]
    five = [(math.cos(math.pi / 2 + 2 * math.pi * k / 5), math.sin(math.pi / 2 + 2 * math.pi * k / 5)) for k in range(5)]

    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.75))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04, wspace=0.08)
    panel(axes[0], two, "One feature per dimension",
          "$\\delta$ changes only the\nfeature it is aligned with")
    panel(axes[1], five, "Five features, two dimensions",
          "$\\delta$ also changes the four\noverlapping features")

    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "superposition_intuition.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / "superposition_intuition.png", dpi=250)
    plt.close(fig)
    print(f"wrote {OUT / 'superposition_intuition.pdf'} and .png")


if __name__ == "__main__":
    main()
