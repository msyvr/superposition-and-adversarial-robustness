"""Set (c)'s figure for the paper: robust against non-robust training data, per measure and condition (week 9, B3).

Reads committed results only (no GPU, no network), from the repository root:
  - scripts/set_c/week5_b3/set_c_values.csv: every model's value in every condition (#75);
  - scripts/set_c/week5_b3/set_c_outcomes.json: each group's values and means as the outcome report has them (#75).
One panel per measure: the count, the comparison statistic and the TopK error at k = 16. Each point is one model's
value divided by the non-robust-data group's mean in that condition, so 1 is that group's mean. The three models
trained on robust data are colored by condition, with their mean as a bar and a label; the three trained on
non-robust data are gray. The script stops if the values and the outcome report disagree.

The conditions keep the colors and markers of the paper's other figures: raw green triangles, globally rescaled
orange squares, standardized blue circles.

Writes paper-figures/set_c.pdf (and a .png beside it).

Run from the repository root:
    MPLBACKEND=Agg uv run python scripts/set_c/week9_b3/figure.py
"""

import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42  # TrueType; the conference kits reject Type 3 fonts

ROOT = Path(__file__).resolve().parents[3]
VALUES = ROOT / "scripts/set_c/week5_b3/set_c_values.csv"
OUTCOMES = ROOT / "scripts/set_c/week5_b3/set_c_outcomes.json"
OUT = ROOT / "paper-figures"

GROUPS = ("robust", "non_robust")
PANELS = (("count", "Effective count", ("raw", "rescale", "standardize")),
          ("comparison", "Comparison statistic", ("raw", "rescale", "standardize")),
          ("topk_k16", "TopK error ($k = 16$)", ("standardize", "rescale")))
# The conditions' colors and markers, as in X3's figure. They pass the color-vision checks as a set.
CONDITIONS = {"raw": ("#00b894", "^", "raw"), "rescale": ("#eb6834", "s", "globally\nrescaled"),
              "standardize": ("#2a78d6", "o", "standardized")}
INK, MUTED, GRID, REFERENCE = "#222222", "#666666", "#e6e6e6", "#8a8a8a"
GROUP_OFFSET, MODEL_OFFSETS = 0.15, (-0.065, 0.0, 0.065)
MATCH_TOLERANCE = 1e-9  # the outcome report's values and means against the ones read from set_c_values.csv


def read_values(path: Path = VALUES) -> dict:
    """{(measure, condition, group): the three models' values in run order}."""
    out = {}
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["run"]))
    for row in rows:
        for measure, _, conditions in PANELS:
            if row["condition"] in conditions:
                out.setdefault((measure, row["condition"], row["group"]), []).append(float(row[measure]))
    return out


def check_against_report(key: tuple, values: dict, report: dict) -> None:
    """Stop unless the outcome report has the same models' values and means for this measure and condition."""
    measure, condition = key
    for group in GROUPS:
        mine = values[(measure, condition, group)]
        theirs = report[group]
        same = len(mine) == len(theirs) and all(abs(a - b) <= MATCH_TOLERANCE for a, b in zip(mine, theirs, strict=False))
        if not same or abs(statistics.fmean(mine) - report[f"{group}_mean"]) > MATCH_TOLERANCE:
            sys.exit(f"{measure}, {condition}, {group}: set_c_values.csv gives {mine}, the report {theirs} "
                     f"with mean {report[f'{group}_mean']}")


def cells(values: Path = VALUES, outcomes: Path = OUTCOMES) -> list[dict]:
    """One cell per measure and condition: each group's values over the non-robust-data group's mean."""
    v = read_values(values)
    table = json.loads(Path(outcomes).read_text(encoding="utf-8"))["table"]
    reports = {(r["measure"], r["condition"]): r for r in table}
    out = []
    for measure, _, conditions in PANELS:
        for condition in conditions:
            report = reports.get((measure, condition))
            if report is None:
                sys.exit(f"{outcomes} has no row for {measure}, {condition}")
            check_against_report((measure, condition), v, report)
            reference = statistics.fmean(v[(measure, condition, "non_robust")])
            scaled = {group: [x / reference for x in v[(measure, condition, group)]] for group in GROUPS}
            out.append({"measure": measure, "condition": condition, **scaled,
                        "ratio": statistics.fmean(scaled["robust"])})
    return out


def style(ax) -> None:
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw_cell(ax, position: int, cell: dict) -> None:
    """One condition: the robust-data models in the condition's color with their mean, the others in gray."""
    color, marker, _ = CONDITIONS[cell["condition"]]
    robust_x, other_x = position - GROUP_OFFSET, position + GROUP_OFFSET
    ax.plot([robust_x - 0.115, robust_x + 0.115], [cell["ratio"]] * 2, color=color, linewidth=1.6,
            solid_capstyle="butt", zorder=2)
    ax.plot([robust_x + d for d in MODEL_OFFSETS], cell["robust"], linestyle="none", marker=marker, markersize=5.2,
            markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.7, zorder=3)
    ax.plot([other_x + d for d in MODEL_OFFSETS], cell["non_robust"], linestyle="none", marker=marker, markersize=5.2,
            markerfacecolor=REFERENCE, markeredgecolor="white", markeredgewidth=0.7, zorder=3)
    ax.text(robust_x, max(cell["robust"]) + 0.13, f"{cell['ratio']:.1f}×", fontsize=7, color=INK, ha="center",
            va="bottom")


def draw(all_cells: list[dict], out: Path = OUT) -> None:
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(7.0, 2.6), constrained_layout=True, sharey=True,
                             gridspec_kw={"width_ratios": [len(conditions) for _, _, conditions in PANELS]})
    for ax, (measure, title, conditions) in zip(axes, PANELS, strict=True):
        style(ax)
        ax.axhline(1.0, color="#999999", linewidth=0.9, zorder=1)
        for position, condition in enumerate(conditions):
            cell = next(c for c in all_cells if c["measure"] == measure and c["condition"] == condition)
            draw_cell(ax, position, cell)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xticks(range(len(conditions)), [CONDITIONS[c][2] for c in conditions])
        ax.set_xlim(-0.55, len(conditions) - 0.45)
        ax.set_ylim(0, 4.1)
        ax.set_yticks(range(5))
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False)  # the panels share the first one's axis
    axes[0].set_ylabel("value / non-robust-data mean", fontsize=7.5, color=MUTED)
    handles = [plt.Line2D([], [], linestyle="none", marker="o", markersize=5.2, markerfacecolor=INK,
                          markeredgecolor="white", label="trained on robust data (colored by condition)"),
               plt.Line2D([], [], linestyle="none", marker="o", markersize=5.2, markerfacecolor=REFERENCE,
                          markeredgecolor="white", label="trained on non-robust data"),
               plt.Line2D([], [], color=INK, linewidth=1.6, label="mean of the three models")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=7.5, handletextpad=0.4,
               columnspacing=1.4)
    Path(out).mkdir(exist_ok=True)
    fig.savefig(Path(out) / "set_c.pdf", metadata={"CreationDate": None})
    fig.savefig(Path(out) / "set_c.png", dpi=200)
    plt.close(fig)


def main() -> None:
    for path in (VALUES, OUTCOMES):
        if not path.exists():
            sys.exit(f"missing committed input: {path}")
    draw(cells())
    print(f"wrote {OUT / 'set_c.pdf'} and .png")


if __name__ == "__main__":
    main()
