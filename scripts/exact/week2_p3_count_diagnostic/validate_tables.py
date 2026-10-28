"""Recompute the original P3 gate and cross-check the committed fit tables."""

import csv
import json
from pathlib import Path

from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent


def main():
    summary = json.loads((HERE / "summary.json").read_text())
    with (HERE / "p3_validation_summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 300
    assert len({(r["sparsity_index"], r["restart"]) for r in rows}) == 300
    correlation = float(spearmanr([float(r["stored_count"]) for r in rows], [float(r["count_raw"]) for r in rows]).statistic)
    assert abs(correlation - summary["original_P3"]["raw_spearman"]) < 1e-12
    assert correlation < summary["original_P3"]["threshold"]
    with (HERE / "fit_summary.csv").open(newline="") as handle:
        fits = list(csv.DictReader(handle))
    assert len(fits) == len(summary["fits"]) == 14
    replay = json.loads((HERE / "replay_summary.json").read_text())
    replay_fits = {(c["index"], c["restart"], f["seed"]): f for c in replay["cases"] for f in c["fits"]}
    for fit, row in zip(summary["fits"], fits):
        key = tuple(fit[k] for k in ["index", "restart", "seed"])
        for field in ["count", "active_atoms", "stored_source_columns", "heldout_fvu", "largest_atom_activity_share"]:
            assert abs(float(row[field]) - fit[field]) < 1e-12
            assert abs(replay_fits[key][field] - fit[field]) < 1e-12
    print(json.dumps({"original_models": 300, "raw_spearman": correlation, "required": summary["original_P3"]["threshold"], "P3": "FAIL", "selected_fit_records_checked": 14, "scope": "Committed tables only; no dictionary fitting or replay."}, indent=2))


if __name__ == "__main__":
    main()
