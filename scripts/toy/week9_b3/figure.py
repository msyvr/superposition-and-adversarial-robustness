"""The toy's figure for the paper: features per dimension and normalized vulnerability by sparsity (week 9, B3).

Reads committed results only (no GPU, no network), from the repository root:
  - scripts/toy/week3_b8/readouts_{standard,adversarial,penalty}.json: every model's readouts, and their means and
    standard deviations at each sparsity (#26);
  - scripts/toy/week2_b2/p4.json: the superposition range, the sparsities the registered outcomes average over;
  - scripts/toy/week3_b7/inclusion.json: the sparsities B7 excluded (none).
Each line is an arm's mean over its ten restarts at each of the 30 sparsities, with a band of one standard deviation.
The means and standard deviations are recomputed from the models' rows, and the script stops if they differ from the
committed ones.

The arms keep the colors and markers of B9's figures and of the short paper's Figure 3: standard blue, adversarial
orange, penalty green.

Writes paper-figures/toy_readouts.pdf (and a .png beside it).

Run from the repository root:
    MPLBACKEND=Agg uv run python scripts/toy/week9_b3/figure.py
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42  # TrueType; the conference kits reject Type 3 fonts

ROOT = Path(__file__).resolve().parents[3]
READOUTS = ROOT / "scripts/toy/week3_b8"
P4 = ROOT / "scripts/toy/week2_b2/p4.json"
INCLUSION = ROOT / "scripts/toy/week3_b7/inclusion.json"
OUT = ROOT / "paper-figures"

ARMS = ("standard", "adversarial", "penalty")
# The palette's first three slots in fixed order by arm, as in B9's figures. They pass the color-vision checks as a
# set; the green is below 3:1 against white, so each arm also has its own marker and a legend entry.
STYLE = {"standard": ("#2a78d6", "o", "standard"), "adversarial": ("#eb6834", "s", "adversarial training"),
         "penalty": ("#1baf7a", "^", "weight penalty, matched on norm")}
# The penalty arm is tuned to the adversarial arm's norm, so their lines can coincide: the adversarial arm is drawn
# last with the smaller marker, and the penalty arm's larger triangle shows around it.
DRAW_ORDER = ("standard", "penalty", "adversarial")
MARKER_SIZE = {"standard": 3.0, "penalty": 4.2, "adversarial": 2.8}
PANELS = (("fpd", r"Features per dimension, $\|W\|_F^2 / 20$"),
          ("vulnerability", "Normalized vulnerability"))
INK, MUTED, GRID, BAND = "#222222", "#666666", "#e6e6e6", "#f1f0ec"
MATCH_TOLERANCE = 1e-9  # the committed means and standard deviations against the recomputed ones


def load(readouts: Path = READOUTS, p4: Path = P4, inclusion: Path = INCLUSION) -> dict:
    """Each arm's model rows and committed per-sparsity summary, the superposition range and B7's exclusions."""
    files = {arm: json.loads((Path(readouts) / f"readouts_{arm}.json").read_text(encoding="utf-8")) for arm in ARMS}
    return {"rows": {arm: f["models"] for arm, f in files.items()},
            "summary": {arm: f["by_sparsity"] for arm, f in files.items()},
            "superposition": json.loads(Path(p4).read_text(encoding="utf-8"))["superposition_range"]["sparsities"],
            "excluded": [e["index"] for e in json.loads(Path(inclusion).read_text(encoding="utf-8"))["excluded"]]}


def series(data: dict, name: str) -> dict:
    """{arm: sparsity, mean and standard deviation over restarts, by sparsity} for one readout."""
    out = {}
    for arm in ARMS:
        cells = {}
        for row in data["rows"][arm]:
            cells.setdefault((row["sparsity_index"], row["sparsity"]), []).append(row[name])
        keys = sorted(cells)
        means = [statistics.fmean(cells[k]) for k in keys]
        sds = [statistics.stdev(cells[k]) for k in keys]
        for (index, _), mean, sd, committed in zip(keys, means, sds, data["summary"][arm], strict=True):
            theirs = (committed["sparsity_index"], committed[f"{name}_mean"], committed[f"{name}_sd"])
            if theirs[0] != index or abs(theirs[1] - mean) > MATCH_TOLERANCE or abs(theirs[2] - sd) > MATCH_TOLERANCE:
                sys.exit(f"{arm}, {name}, sparsity {index}: the models give {mean} ± {sd}, the summary {theirs[1:]}")
        out[arm] = {"sparsity": [s for _, s in keys], "mean": means, "sd": sds}
    return out


def superposition_span(data: dict) -> tuple:
    """The lowest and highest sparsity of the superposition range."""
    return min(data["superposition"]), max(data["superposition"])


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw_panel(ax, lines: dict, span: tuple) -> None:
    """One readout: the shaded superposition range, then each arm's band and line."""
    ax.axvspan(*span, color=BAND, linewidth=0, zorder=0)
    for z, arm in enumerate(DRAW_ORDER):
        color, marker, _ = STYLE[arm]
        x, mean, sd = lines[arm]["sparsity"], lines[arm]["mean"], lines[arm]["sd"]
        ax.fill_between(x, [m - s for m, s in zip(mean, sd, strict=True)],
                        [m + s for m, s in zip(mean, sd, strict=True)], color=color, alpha=0.18, linewidth=0, zorder=1)
        ax.plot(x, mean, color=color, linewidth=1.3, marker=marker, markersize=MARKER_SIZE[arm],
                markeredgecolor="white", markeredgewidth=0.5, solid_capstyle="round", zorder=2 + z)


def draw(data: dict, out: Path = OUT) -> None:
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), constrained_layout=True)
    span = superposition_span(data)
    for ax, (name, title) in zip(axes, PANELS, strict=True):
        style(ax)
        draw_panel(ax, series(data, name), span)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("Sparsity $S$", fontsize=7.5, color=MUTED)
        ax.set_xlim(-0.03, 0.93)
    axes[1].axhline(1.0, color="#999999", linewidth=0.9, zorder=1.5)
    axes[0].text(span[0] + 0.012, 0.965, "superposition range", transform=axes[0].get_xaxis_transform(), fontsize=7,
                 color=MUTED, va="top", ha="left")
    handles = [plt.Line2D([], [], color=color, linewidth=1.3, marker=marker, markersize=4.2, markeredgecolor="white",
                          markeredgewidth=0.5, label=label) for color, marker, label in (STYLE[a] for a in ARMS)]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=7.5, handletextpad=0.5,
               columnspacing=1.6)
    Path(out).mkdir(exist_ok=True)
    fig.savefig(Path(out) / "toy_readouts.pdf", metadata={"CreationDate": None})
    fig.savefig(Path(out) / "toy_readouts.png", dpi=200)
    plt.close(fig)


def main() -> None:
    paths = [READOUTS / f"readouts_{arm}.json" for arm in ARMS] + [P4, INCLUSION]
    for path in paths:
        if not path.exists():
            sys.exit(f"missing committed input: {path}")
    draw(load())
    print(f"wrote {OUT / 'toy_readouts.pdf'} and .png")


if __name__ == "__main__":
    main()
