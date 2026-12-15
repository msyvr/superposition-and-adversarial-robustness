"""X3's figure: each measure on each synthetic set against its registered reading (week 9, B2).

Reads committed results only (no GPU, no network), from the repository root:
  - scripts/x3/week8_b2/values.csv: every fit's value (#98);
  - scripts/x3/week8_b2/x3_readings.json: each registered expectation and the reading the rule gave (#98).
Each point is one autoencoder seed's change against x-hat, as a percent of x-hat's value at that seed, for the count
and for the TopK error at k = 16 (the primary). The shaded region of each cell is what the section registered
("December 5, 2026: X3's expected readings", revised December 8): a rise, a fall, or no change within 5 percent. A
hollow marker is a reading the rule called not met. The script stops if the values and the report disagree.

The tight frame lowers the overlap between columns and also makes D'D'^T proportional to the identity, so a reading
on it cannot be put down to overlap alone; the figure's label for that input names both changes.

Writes paper-figures/x3_readings.pdf (and a .png beside it).

Run from the repository root:
    MPLBACKEND=Agg uv run python scripts/x3/week9_b2/figure.py
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.rcParams["pdf.fonttype"] = 42  # TrueType; the conference kits reject Type 3 fonts

ROOT = Path(__file__).resolve().parents[3]
VALUES = ROOT / "scripts/x3/week8_b2/values.csv"
READINGS = ROOT / "scripts/x3/week8_b2/x3_readings.json"
OUT = ROOT / "paper-figures"

PRIMARY_K = 16
UNCHANGED_PERCENT = 5.0                     # the registered tolerance
SEEDS = (1001, 1002)
INPUTS = ("double", "tight_frame", "drop")
# The tight frame changes two things: the overlap between columns falls, and D'D'^T becomes proportional to the
# identity, which evens out the synthetic activations' covariance. Its label names both (Monica's review of #106).
INPUT_LABELS = {"double": "Doubled\n$D' = 2D$", "tight_frame": "Tight frame\nlower overlap,\n$D'D'^{\\top} \\propto I$",
                "drop": "Dropped\n25% of columns"}
MEASURES = {"count": "Effective count", "topk": f"TopK error ($k = {PRIMARY_K}$)"}
# Blue and orange keep their meaning from the paper's other figures (standardized, globally rescaled); the three
# pass the color-vision checks as a set, and each condition also has its own marker.
CONDITIONS = {"raw": ("#00b894", "^", "raw"), "rescale": ("#eb6834", "s", "globally rescaled"),
              "standardize": ("#2a78d6", "o", "standardized")}
INK, MUTED, GRID, BAND = "#222222", "#666666", "#e6e6e6", "#efefef"
CELL_WIDTH, SEED_OFFSET = 0.26, 0.045
MATCH_TOLERANCE = 1e-9                      # the report's changes against the ones recomputed from values.csv


def read_values(path: Path = VALUES) -> dict:
    """{(input, measure, condition, seed): value} for the count at the registered penalty and TopK at k = 16."""
    out = {}
    with Path(path).open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            primary = (r["measure"] == "count" and float(r["lambda"]) == 0.1) or (
                r["measure"] == "topk" and int(r["k"]) == PRIMARY_K)
            if primary:
                out[(r["input"], r["measure"], r["condition"], int(r["seed"]))] = float(r["value"])
    return out


def cells(values: Path = VALUES, readings: Path = READINGS) -> list[dict]:
    """One cell per set, measure and condition: both seeds' percent change against x-hat, and the registered reading."""
    v = read_values(values)
    report = json.loads(Path(readings).read_text(encoding="utf-8"))
    rows = {(r["input"], r["measure"], r["condition"]): r for r in report["readings"] if r["primary"]}
    out = []
    for name in INPUTS:
        for measure in MEASURES:
            for condition in CONDITIONS:
                row = rows.get((name, measure, condition))
                if row is None:
                    sys.exit(f"{readings} has no primary reading for {name}, {measure}, {condition}")
                base = [v[("xhat", measure, condition, s)] for s in SEEDS]
                change = [v[(name, measure, condition, s)] - b for s, b in zip(SEEDS, base)]
                reported = [row["changes"][str(s)] for s in SEEDS]
                if any(abs(a - b) > MATCH_TOLERANCE for a, b in zip(change, reported)):
                    sys.exit(f"{name}, {measure}, {condition}: values.csv gives {change}, the report {reported}")
                out.append({"input": name, "measure": measure, "condition": condition, "expected": row["expected"],
                            "reading": row["reading"], "percent": [100 * c / b for c, b in zip(change, base)]})
    return out


def band(expected: str, low: float, high: float) -> tuple:
    """The part of [low, high] percent that a registered expectation allows."""
    if expected == "rises":
        return (0, high)
    if expected == "falls":
        return (low, 0)
    if expected == "unchanged":
        return (-UNCHANGED_PERCENT, UNCHANGED_PERCENT)
    raise ValueError(f"no registered region for {expected!r}")


def style(ax):
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw(all_cells: list[dict], out: Path = OUT) -> None:
    low, high = -24.0, 32.0
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True, sharey=True)
    offsets = dict(zip(CONDITIONS, (-CELL_WIDTH, 0.0, CELL_WIDTH)))
    for ax, (measure, title) in zip(axes, MEASURES.items()):
        style(ax)
        for cell in (c for c in all_cells if c["measure"] == measure):
            color, marker, _ = CONDITIONS[cell["condition"]]
            x = INPUTS.index(cell["input"]) + offsets[cell["condition"]]
            bottom, top = band(cell["expected"], low, high)
            ax.fill_between([x - CELL_WIDTH / 2 + 0.01, x + CELL_WIDTH / 2 - 0.01], bottom, top, color=BAND,
                            linewidth=0, zorder=1)
            met = cell["reading"] == "met"
            ax.plot([x - SEED_OFFSET, x + SEED_OFFSET], cell["percent"], linestyle="none", marker=marker,
                    markersize=5.2, markerfacecolor=color if met else "white", markeredgecolor=color if not met
                    else "white", markeredgewidth=1.3 if not met else 0.7, zorder=3)
        ax.axhline(0, color="#999999", linewidth=0.9, zorder=2)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xticks(range(len(INPUTS)), [INPUT_LABELS[n] for n in INPUTS])
        ax.set_xlim(-0.55, len(INPUTS) - 0.45)
        ax.set_ylim(low, high)
    axes[0].set_ylabel(r"change against $\hat{x}$ (%)", fontsize=7.5, color=MUTED)
    axes[0].text(0.66, 17.0, "registered: falls\nmeasured: rises", fontsize=7, color=INK, va="center", ha="left")
    handles = [Line2D([], [], linestyle="none", marker=m, markersize=5.2, markerfacecolor=c, markeredgecolor="white",
                      label=label) for c, m, label in CONDITIONS.values()]
    handles += [Patch(facecolor=BAND, edgecolor="none", label="registered reading"),
                Line2D([], [], linestyle="none", marker="o", markersize=5.2, markerfacecolor="white",
                       markeredgecolor=MUTED, markeredgewidth=1.3, label="hollow: not met")]
    fig.legend(handles=handles, loc="outside upper center", ncol=5, frameon=False, fontsize=7.5, handletextpad=0.3,
               columnspacing=1.2)
    Path(out).mkdir(exist_ok=True)
    fig.savefig(Path(out) / "x3_readings.pdf", metadata={"CreationDate": None})
    fig.savefig(Path(out) / "x3_readings.png", dpi=200)
    plt.close(fig)


def main() -> None:
    for path in (VALUES, READINGS):
        if not path.exists():
            sys.exit(f"missing committed input: {path}")
    draw(cells())
    print(f"wrote {OUT / 'x3_readings.pdf'} and .png")


if __name__ == "__main__":
    main()
