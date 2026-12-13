"""The short paper's Figure 5: the TopK error against training epsilon in three model sets.

Reads committed results only (no GPU, no network), from the repository root:
  - set (b), CIFAR-10 ResNet-18, five runs per epsilon: scripts/set_b/week5_c5/c4_values_t4x5_ref.csv (#69),
    TopK k = 16, the normalized values P (standardized) and G (globally rescaled);
  - ImageNet ResNet-50, l2: scripts/set_a/week3_c6/set_a_c6_resnet50.csv (#54), one model per epsilon;
  - ImageNet ResNet-18, l2: scripts/set_a/week5_resnet18/outcome.json (#78), one model per epsilon.
Each ImageNet series is normalized by its epsilon = 0 model; set (b)'s values are already normalized by the mean of its
five epsilon = 0 models.

Writes paper-figures/topk_model_sets.pdf (and a .png beside it).

Run from the repository root:
    MPLBACKEND=Agg uv run --with matplotlib python scripts/paper/topk_model_sets.py
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42  # TrueType; the AAAI-27 kit rejects Type 3 fonts

ROOT = Path(__file__).resolve().parents[2]
SET_B = ROOT / "scripts/set_b/week5_c5/c4_values_t4x5_ref.csv"
RESNET50 = ROOT / "scripts/set_a/week3_c6/set_a_c6_resnet50.csv"
RESNET18 = ROOT / "scripts/set_a/week5_resnet18/outcome.json"
OUT = ROOT / "paper-figures"

BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical pair, checked for color-vision deficiency separation
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"


def read_set_b():
    """Set (b)'s normalized TopK values, by epsilon: (epsilons, P per epsilon, G per epsilon)."""
    with SET_B.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["measure"] == "topk"]
    if len(rows) != 20:
        sys.exit(f"expected 20 TopK rows in {SET_B}, found {len(rows)}")
    eps = sorted({float(r["epsilon"]) for r in rows})
    p = {e: [float(r["p_normalized"]) for r in rows if float(r["epsilon"]) == e] for e in eps}
    g = {e: [float(r["g_normalized"]) for r in rows if float(r["epsilon"]) == e] for e in eps}
    return eps, p, g


def read_resnet50():
    with RESNET50.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    eps = [float(r["l2_epsilon"]) for r in rows]
    p = [float(r["topk_standardize_k16"]) for r in rows]
    g = [float(r["topk_rescale_k16"]) for r in rows]
    if eps[0] != 0.0:
        sys.exit(f"{RESNET50}: the first row must be epsilon = 0")
    return eps, [v / p[0] for v in p], [v / g[0] for v in g]


def read_resnet18():
    outcome = json.loads(RESNET18.read_text(encoding="utf-8"))
    eps = [float(e) for e in outcome["epsilons"]]
    p = [float(v) for v in outcome["values"]["topk_standardize_k16"]]
    g = [float(v) for v in outcome["values"]["topk_rescale_k16"]]
    if eps[0] != 0.0:
        sys.exit(f"{RESNET18}: the first epsilon must be 0")
    return eps, [v / p[0] for v in p], [v / g[0] for v in g]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(colors=MUTED, labelsize=7.5)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axhline(1.0, color="#bbbbbb", linewidth=0.9, zorder=1)


def main():
    for path in (SET_B, RESNET50, RESNET18):
        if not path.exists():
            sys.exit(f"missing committed input: {path}")
    eps_b, p_b, g_b = read_set_b()
    panels = [
        (r"CIFAR-10 ResNet-18, $\ell_\infty$", eps_b, [sum(p_b[e]) / len(p_b[e]) for e in eps_b],
         [sum(g_b[e]) / len(g_b[e]) for e in eps_b], (p_b, g_b), r"training $\epsilon$ ($\ell_\infty$)"),
        (r"ImageNet ResNet-50, $\ell_2$", *read_resnet50(), None, r"training $\epsilon$ ($\ell_2$)"),
        (r"ImageNet ResNet-18, $\ell_2$", *read_resnet18(), None, r"training $\epsilon$ ($\ell_2$)"),
    ]

    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), constrained_layout=True)
    for ax, (title, eps, p, g, points, xlabel) in zip(axes, panels):
        style(ax)
        if points is not None:
            offset = (max(eps) - min(eps)) * 0.012
            for e in eps:
                ax.scatter([e - offset] * len(points[0][e]), points[0][e], s=7, color=BLUE, alpha=0.35, linewidths=0)
                ax.scatter([e + offset] * len(points[1][e]), points[1][e], s=7, color=ORANGE, alpha=0.35,
                           linewidths=0)
        ax.plot(eps, p, color=BLUE, linewidth=1.6, marker="o", markersize=3.5, label="$P$: standardized, as published")
        ax.plot(eps, g, color=ORANGE, linewidth=1.6, linestyle="--", marker="s", markersize=3.5,
                label="$G$: globally rescaled")
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel(xlabel, fontsize=7.5, color=MUTED)
        ax.set_xticks(eps)
    axes[0].set_ylabel(r"TopK error / $\epsilon = 0$ error", fontsize=7.5, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, fontsize=7.5)

    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "topk_model_sets.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / "topk_model_sets.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / 'topk_model_sets.pdf'} and .png")


if __name__ == "__main__":
    main()
