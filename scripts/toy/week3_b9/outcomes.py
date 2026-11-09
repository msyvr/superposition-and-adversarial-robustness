"""Week 3, task B9: the toy's outcomes, by decision.py, and a figure of each readout against sparsity by arm.

Reads B8's readouts of the three arms, B7's inclusion, and B2's superposition range. Each readout is averaged per
restart over the superposition range less the sparsities the inclusion check excludes (iuha.toy.outcomes), and:
  outcome_fpd.json           FPD's outcome: its reproduction test (adversarial minus standard), the vulnerability
                             differences that decide it, and the fixed-energy interference and stored count beside it;
  outcome_interference.json  the same for squared-dot interference, judged on its own;
  outcome_count.json         the count against the stored count, adversarial minus standard in each condition, and
                             Δ between raw and globally rescaled, with no outcome;
  figures/{readout}.png      each readout's mean over restarts against sparsity, by arm, with one standard deviation.
Each results file holds the per-restart values it was computed from, so it can be rechecked by hand.

    uv run python scripts/toy/week3_b9/outcomes.py

--readouts, --inclusion, --p4 and --out-dir are for quick checks and rechecks on other files.
"""

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from iuha.config import ROOT
from iuha.decision import TOY_ARMS, TOY_CONDITIONS, TOY_COUNT_ARMS
from iuha.provenance import code_version
from iuha.toy.grid import file_sha256, json_safe, mean_and_sd
from iuha.toy.outcomes import (
    WEIGHT_MEASURES,
    count_outcome,
    kept_sparsities,
    restart_means,
    weight_outcomes,
)

READOUTS = ROOT / "scripts" / "toy" / "week3_b8"
INCLUSION = ROOT / "scripts" / "toy" / "week3_b7" / "inclusion.json"
P4 = ROOT / "scripts" / "toy" / "week2_b2" / "p4.json"
OUT_DIR = Path(__file__).parent

# The reference palette's first three categorical slots, in fixed order by arm (validated: CVD ΔE 9.2, normal 27.6).
COLORS = {"standard": "#2a78d6", "adversarial": "#eb6834", "penalty": "#1baf7a"}
MARKERS = {"standard": "o", "adversarial": "s", "penalty": "^"}  # secondary encoding: identity is never color alone
# The penalty arm is tuned to the adversarial arm's FPD, so their lines can coincide: the adversarial arm is drawn
# last with the smaller marker, so the penalty arm's larger triangle shows around it.
DRAW_ORDER = ("standard", "penalty", "adversarial")
MARKER_SIZE = {"standard": 5, "penalty": 7, "adversarial": 4.5}
INK = {"surface": "#fcfcfb", "primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
       "grid": "#e1e0d9", "axis": "#c3c2b7", "range": "#f1f0ec"}
PLOTTED = {
    "stored_count": "stored count (columns with norm ≥ 0.5)",
    "fpd": "features per dimension, ‖W‖²_F / 20",
    "interference": "squared-dot interference",
    "fixed_energy_interference": "fixed-energy interference",
    "worst_case_cosine_stored_mean": "worst-case cosine, mean over stored features",
    "code_mean_norm": "hidden code mean norm",
    "attacked_over_clean": "attacked / clean reconstruction error",
    "vulnerability": "vulnerability (attacked / clean, over the arm's S = 0)",
    "count_raw": "effective count, raw codes",
    "count_rescale": "effective count, global rescale",
    "count_standardize": "effective count, per-channel standardized",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="The toy's outcomes (week 3, task B9).")
    parser.add_argument("--readouts", type=Path, default=READOUTS, help="B8's readouts_{arm}.json")
    parser.add_argument("--inclusion", type=Path, default=INCLUSION, help="B7's results")
    parser.add_argument("--p4", type=Path, default=P4, help="B2's results, for the superposition range")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="where the results and figures go")
    return parser.parse_args(argv)


def read_inputs(args):
    """Each arm's rows, the kept sparsities, and the digests of the files they came from. The penalty arm's readouts
    must have been made after this inclusion file (B8 records its digest)."""
    paths = {arm: args.readouts / f"readouts_{arm}.json" for arm in TOY_ARMS}
    readouts = {arm: json.loads(p.read_text()) for arm, p in paths.items()}
    if readouts["penalty"]["inclusion_sha256"] != file_sha256(args.inclusion):
        raise SystemExit("the penalty arm's readouts were made with another inclusion file than this one")
    inclusion = json.loads(args.inclusion.read_text())
    superposition = json.loads(args.p4.read_text())["superposition_range"]["indices"]
    kept = kept_sparsities(superposition, inclusion["kept"])
    sources = {**{f"readouts_{arm}": file_sha256(p) for arm, p in paths.items()},
               "inclusion": file_sha256(args.inclusion), "p4": file_sha256(args.p4)}
    rows = {arm: r["models"] for arm, r in readouts.items()}
    return rows, superposition, inclusion, kept, sources


def header(kept, superposition, inclusion, sources):
    return {
        "rule": "docs/prereg.md: restart values averaged over the superposition range less the excluded sparsities, "
        "Welch t intervals across the restarts (iuha.decision)",
        "kept_sparsity_indices": kept,
        "superposition_range": superposition,
        "excluded_by_inclusion": [e["index"] for e in inclusion["excluded"]],
        "sources_sha256": sources,
        "code": code_version(("src", "config.toml", "scripts/toy")),
    }


def per_restart(rows, arms, kept, names):
    return {name: {arm: restart_means(rows[arm], kept, name) for arm in arms} for name in names}


def write(path, value):
    path.write_text(json.dumps(json_safe(value), indent=2) + "\n")


def figure(rows, name, label, superposition, excluded, out):
    """The readout's mean over restarts at each sparsity, by arm, with a band of one standard deviation."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    fig.patch.set_facecolor(INK["surface"])
    ax.set_facecolor(INK["surface"])
    grid = sorted({(r["sparsity_index"], r["sparsity"]) for r in rows["standard"]})
    sparsity = dict(grid)
    in_range = [sparsity[k] for k in superposition if k in sparsity]
    if in_range:
        ax.axvspan(min(in_range), max(in_range), color=INK["range"], zorder=0, lw=0)
    for z, arm in enumerate(DRAW_ORDER):
        cells = [[r[name] for r in rows[arm] if r["sparsity_index"] == k] for k, _ in grid]
        stats = [mean_and_sd([math.nan if v is None else v for v in cell]) for cell in cells]
        xs = [s for _, s in grid]
        means = [m for m, _ in stats]
        low = [m - (0 if math.isnan(sd) else sd) for m, sd in stats]
        high = [m + (0 if math.isnan(sd) else sd) for m, sd in stats]
        ax.fill_between(xs, low, high, color=COLORS[arm], alpha=0.16, lw=0, zorder=1)
        ax.plot(xs, means, color=COLORS[arm], lw=2, solid_capstyle="round", solid_joinstyle="round",
                marker=MARKERS[arm], ms=MARKER_SIZE[arm], mec=INK["surface"], mew=1, label=arm, zorder=2 + z)
    for k in excluded:
        if k in sparsity:
            ax.plot(sparsity[k], 0, transform=ax.get_xaxis_transform(), marker="x", ms=6, color=INK["muted"],
                    clip_on=False, zorder=3)
    ax.set_title(label, color=INK["primary"], fontsize=11, loc="left", pad=24)
    ax.set_xlabel("sparsity S (shaded: superposition range; × excluded by inclusion)", color=INK["secondary"],
                  fontsize=9)
    ax.grid(True, color=INK["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK["axis"])
    ax.tick_params(colors=INK["muted"], labelsize=8)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(arm) for arm in TOY_ARMS]  # the legend in the arms' fixed order, above the plot
    legend = ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, fontsize=8, ncol=3,
                       loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2, handlelength=2.4)
    for text in legend.get_texts():
        text.set_color(INK["primary"])
    fig.tight_layout()
    fig.savefig(out, facecolor=INK["surface"])
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    rows, superposition, inclusion, kept, sources = read_inputs(args)
    common = header(kept, superposition, inclusion, sources)

    weights = weight_outcomes(rows, kept)
    inputs = per_restart(rows, TOY_ARMS, kept, ("fpd", "interference", "vulnerability",
                                                "fixed_energy_interference", "stored_count"))
    for measure in WEIGHT_MEASURES:
        write(args.out_dir / f"outcome_{measure}.json", {
            "task": f"Week 3 B9: the toy outcome for {measure}, judged on its own",
            **common,
            "result": dataclasses.asdict(weights[measure]),
            "per_restart": {k: inputs[k] for k in (measure, "vulnerability", "fixed_energy_interference",
                                                    "stored_count")},
        })
    count = count_outcome(rows, kept)
    write(args.out_dir / "outcome_count.json", {
        "task": "Week 3 B9: the count in the toy against the stored count (no outcome: no published sign there)",
        **common,
        "result": dataclasses.asdict(count),
        "per_restart": per_restart(rows, TOY_COUNT_ARMS, kept, [*(f"count_{c}" for c in TOY_CONDITIONS),
                                                                "stored_count", "fixed_energy_interference"]),
    })

    figures = args.out_dir / "figures"
    figures.mkdir(exist_ok=True)
    excluded = [e["index"] for e in inclusion["excluded"]]
    for name, label in PLOTTED.items():
        figure(rows, name, label, superposition, excluded, figures / f"{name}.png")

    print(f"kept sparsities: {len(kept)} ({kept[0]} to {kept[-1]}); excluded by inclusion: {excluded}")
    for measure in WEIGHT_MEASURES:
        w = weights[measure]
        print(f"{measure}: {w.outcome.upper()}  reproduction {w.reproduction.estimate:+.4g} "
              f"[{w.reproduction.low:+.4g}, {w.reproduction.high:+.4g}]; vulnerability adv-pen "
              f"{w.vulnerability_adv_minus_pen.estimate:+.4g} [{w.vulnerability_adv_minus_pen.low:+.4g}, "
              f"{w.vulnerability_adv_minus_pen.high:+.4g}], pen-std {w.vulnerability_pen_minus_std.estimate:+.4g} "
              f"[{w.vulnerability_pen_minus_std.low:+.4g}, {w.vulnerability_pen_minus_std.high:+.4g}]")
    print("count adv-std: " + ", ".join(f"{c} {count.count_adv_minus_std[c].estimate:+.3g}" for c in TOY_CONDITIONS)
          + f"; stored count {count.stored_count_adv_minus_std.estimate:+.3g}; Δ {count.delta_adv_minus_std.estimate:+.3g}")
    print(f"written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
