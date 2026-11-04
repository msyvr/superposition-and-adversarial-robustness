"""Independent geometry/aggregation checks and bounded actual-weight detector replay."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
import readout
from scipy.stats import ttest_ind

HERE = Path(__file__).resolve().parent
ARMS = ("standard", "adversarial", "penalty")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    args = parser.parse_args()
    summaries = json.loads((HERE / "summary.json").read_text())
    max_cosine_error, max_mean_error = 0.0, 0.0
    fixtures = []
    for arm in ARMS:
        result = json.loads((HERE / f"{arm}_readouts.json").read_text())
        source = json.loads((args.source_dir / f"readouts_{arm}.json").read_text())
        original = {(r["sparsity_index"], r["restart"]): r for r in source["models"]}
        models = {(r["sparsity_index"], r["restart"]): r for r in result["models"]}
        if len(original) != 300 or len(models) != 300:
            raise ValueError("Incomplete model grid")
        for key, model in models.items():
            row = original[key]
            if model["weights_sha256"] != row["weights_sha256"]:
                raise ValueError("Source checkpoint hash changed")
            geometry = model["geometry_original_weights"]
            if geometry["stored_count"] != row["stored_count"]:
                raise ValueError("Stored set changed")
            error = abs(geometry["mean_cosine_over_stored"] - row["worst_case_cosine_stored_mean"])
            max_cosine_error = max(error, max_cosine_error)
            if error > 2e-6:
                raise ValueError("Original-weight geometry disagrees with B8")
            if any(not 0 <= x["expected_errors_per_example"] <= 100
                   or not np.isfinite(x["monte_carlo_standard_error"]) for x in model["risks"]):
                raise ValueError("Invalid detector result")
        for j, multiplier in enumerate(result["settings"]["noise_multipliers"]):
            restart_means = [statistics.mean(models[i, restart]["risks"][j]["expected_errors_per_example"]
                                            for i in range(4, 30)) for restart in range(1, 11)]
            expected = statistics.mean(restart_means)
            saved = next(r["mean_error"] for r in summaries["arm_means"]
                         if r["arm"] == arm and r["noise_multiplier"] == multiplier)
            max_mean_error = max(max_mean_error, abs(expected - saved))
        # Fixed validation cases cover dense, intermediate and high-sparsity codes.
        # They are software checks, not an additional arm-effect experiment.
        for i in (0, 7, 29):
            model = models[i, 1]
            with np.load(args.checkpoint_root / arm / f"s{i:02d}_r01.npz", allow_pickle=False) as archive:
                w = archive["w"].astype(np.float64) * model["weight_multiplier"]
            seed = [result["settings"]["seed"], i, 1]
            generators = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
            present = generators[0].random((256, 100)) >= model["sparsity"]
            features = present * generators[1].random((256, 100))
            hidden = np.einsum("ni,ji->nj", features, w)
            noise = generators[2].standard_normal((256, 20))
            sigmas = [risk["sigma_per_coordinate"] for risk in model["risks"]]
            produced = readout.simulate(w, model["sparsity"], sigmas, samples=256,
                                       batch_size=256, seed=seed, threshold_fraction=0.5)
            for sigma, stored in zip(sigmas, produced, strict=True):
                predicted = np.zeros(present.shape, dtype=bool)
                for feature in range(100):
                    column = w[:, feature]
                    norm = float(np.sqrt(sum(float(x) ** 2 for x in column)))
                    if norm > 0:
                        projection = np.sum((hidden + sigma * noise) * (column / norm), axis=1)
                        predicted[:, feature] = projection >= 0.5 * norm
                errors = predicted != present
                if float(errors.sum()) / 256 != stored["expected_errors_per_example"]:
                    raise ValueError("Independent detector mean disagrees")
                if (errors.sum(axis=0) / 256).tolist() != stored["errors_per_feature"]:
                    raise ValueError("Independent per-feature decisions disagree")
            fixtures.append({"arm": arm, "sparsity_index": i, "restart": 1,
                             "examples": 256, "noise_levels": 4, "all_decisions_match": True})
    if max_mean_error > 1e-12:
        raise ValueError("Restart-first aggregation disagrees")
    groups = {}
    with (HERE / "restart_readouts.csv").open() as handle:
        for row in csv.DictReader(handle):
            groups.setdefault((row["arm"], float(row["noise_multiplier"])), []).append(
                float(row["mean_error_over_predefined_26_sparsities"]))
    max_interval_error = 0.0
    for row in summaries["contrasts"]:
        left, right = row["contrast"].split(" minus ")
        result = ttest_ind(groups[left, row["noise_multiplier"]],
                           groups[right, row["noise_multiplier"]], equal_var=False)
        interval = result.confidence_interval(0.95)
        max_interval_error = max(max_interval_error, *(abs(a - b) for a, b in zip(
            interval, row["welch_95_interval"], strict=True)))
    if max_interval_error > 1e-12:
        raise ValueError("Welch interval differs from independent SciPy calculation")
    record = {"all_900_geometries_match_B8": True, "max_cosine_discrepancy": max_cosine_error,
              "welch_intervals_checked": 12, "max_welch_interval_discrepancy": max_interval_error,
              "max_independent_mean_discrepancy": max_mean_error, "actual_weight_detector_fixtures": fixtures,
              "limits": "Geometry checked for all 900. Detector implementation independently checked on "
                        "9 fixed checkpoints x 256 examples x 4 levels, not an independent rerun of all90M inputs."}
    (HERE / "verification.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
