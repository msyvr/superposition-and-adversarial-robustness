"""Figure-1 renderer and prediction table, only from completed actual A1 measurements."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from iuha.config import load

MEASURES = [
    "fpd",
    "squared_dot_interference",
    "fixed_energy_interference",
    "effective_count",
    "normalized_topk_error",
]
PREDICTIONS = {
    "scale": ["falls", "falls", "unchanged", "falls", "unchanged"],
    "rotation": ["unchanged", "falls", "falls", "direction measured", "falls"],
    "drop": ["falls", "does not rise", "depends on dropped feature", "falls", "falls"],
}


def entries(source, summary, cfg):
    if summary["status"] != "collected_actual_measurements":
        raise ValueError("Need actual collected measurements, not an input job plan")
    rows = summary["results"]
    lookup = {(r["case"], r["measure"]): r for r in rows}
    expected = {
        (f"{base}_{change}", measure)
        for base in ["pentagon", "toy"]
        for change in ["base", *cfg["changes"]]
        for measure in MEASURES[3:]
    }
    if len(lookup) != len(rows) or set(lookup) != expected:
        raise ValueError("Incomplete or duplicated measurement summary")
    table = []
    for base in ["pentagon", "toy"]:
        for change in cfg["changes"]:
            for index, measure in enumerate(MEASURES):
                if index < 3:
                    reference = source[base]["cases"]["base"][measure]
                    value = source[base]["cases"][change][measure]
                    deltas = [value - reference]
                else:
                    ref, changed = (
                        lookup[(base + "_base", measure)],
                        lookup[(base + "_" + change, measure)],
                    )
                    if (
                        set(ref["seed_ids"]) != set(cfg["sae_seeds"])
                        or ref["seed_ids"] != changed["seed_ids"]
                    ):
                        raise ValueError("Expected matching configured seed IDs")
                    deltas = (
                        np.array(changed["seed_values"]) - np.array(ref["seed_values"])
                    ).tolist()
                    reference, value = ref["mean"], changed["mean"]
                if not np.isfinite([reference, value, *deltas]).all():
                    raise ValueError("Nonfinite result")
                table.append(
                    {
                        "base": base,
                        "change": change,
                        "measure": measure,
                        "prediction": PREDICTIONS[change][index],
                        "base_value": float(reference),
                        "changed_value": float(value),
                        "change_minus_base": float(value - reference),
                        "same_seed_differences": deltas,
                    }
                )
    return table


def render(table, out):
    fig, axes = plt.subplots(1, len(MEASURES), figsize=(17, 6), constrained_layout=True)
    labels = [
        f"{base}: {change}"
        for base in ["pentagon", "toy"]
        for change in ["scale", "rotation", "drop"]
    ]
    for ax, measure in zip(axes, MEASURES, strict=True):
        rows = [r for r in table if r["measure"] == measure]
        for y, row in enumerate(rows):
            deltas = row["same_seed_differences"]
            ax.scatter(
                deltas,
                [y] * len(deltas),
                s=24,
                alpha=0.6,
                color="#235789" if row["base"] == "pentagon" else "#b85c38",
            )
            ax.scatter(row["change_minus_base"], y, color="black", marker="|", s=110)
        ax.axvline(0, color="gray", ls="--", lw=1)
        ax.set(
            title=measure.replace("_", " "),
            xlabel="Changed minus base",
            yticks=range(len(labels)),
            yticklabels=labels,
        )
        ax.invert_yaxis()
    fig.suptitle(
        "Constructed cases: exact weight readouts and measured SAE responses\nDots: same-seed differences; black marks: mean differences. No confidence interval across trained models."
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a1-results", type=Path, required=True)
    parser.add_argument("--measured-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.table.exists():
        raise ValueError(
            "Choose new paths; existing figures/tables are not overwritten"
        )
    table = entries(
        json.loads(args.a1_results.read_text(encoding="utf-8")),
        json.loads(args.measured_summary.read_text(encoding="utf-8")),
        load()["exact"]["week3_a1"],
    )
    render(table, args.out)
    args.table.parent.mkdir(parents=True, exist_ok=True)
    with args.table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(
            {**r, "same_seed_differences": json.dumps(r["same_seed_differences"])}
            for r in table
        )
    print(f"Wrote {len(table)} comparison entries and {args.out}")


if __name__ == "__main__":
    main()
