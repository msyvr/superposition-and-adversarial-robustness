"""Summarize all registered A2 readouts; no new decision rule or model fitting."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import t

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ARMS = ("standard", "adversarial", "penalty")
COLORS = {"standard": "#377eb8", "adversarial": "#e08214", "penalty": "#238b45"}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    reports = {arm: json.loads((HERE / f"{arm}_readouts.json").read_text()) for arm in ARMS}
    settings = reports["standard"]["settings"]
    if any(r["settings"] != settings or len(r["models"]) != 300 for r in reports.values()):
        raise ValueError("All three complete grids must use identical settings")
    noise = settings["noise_multipliers"]
    arrays, cosines = {}, {}
    model_rows, grid_rows, restart_rows, arm_rows = [], [], [], []
    sparsities = sorted({row["sparsity"] for row in reports["standard"]["models"]})
    for arm, report in reports.items():
        risk = np.full((10, 30, len(noise)), np.nan)
        cosine = np.full((10, 30), np.nan)
        seen = set()
        for model in report["models"]:
            i, restart = model["sparsity_index"], model["restart"]
            if (i, restart) in seen:
                raise ValueError("Duplicate model")
            seen.add((i, restart))
            cosine[restart - 1, i] = model["geometry_original_weights"]["mean_cosine_over_stored"]
            for j, row in enumerate(model["risks"]):
                if row["noise_multiplier"] != noise[j]:
                    raise ValueError("Noise order changed")
                risk[restart - 1, i, j] = row["expected_errors_per_example"]
                model_rows.append({"arm": arm, "sparsity_index": i, "sparsity": model["sparsity"],
                                   "restart": restart, "noise_multiplier": noise[j],
                                   "expected_incorrect_concepts": row["expected_errors_per_example"],
                                   "mc_standard_error": row["monte_carlo_standard_error"],
                                   "sigma_per_coordinate": row["sigma_per_coordinate"],
                                   "stored_count": model["geometry_original_weights"]["stored_count"],
                                   "mean_cosine_over_original_stored_set": cosine[restart - 1, i],
                                   "weight_multiplier": model["weight_multiplier"]})
        if len(seen) != 300 or not np.isfinite(risk).all() or not np.isfinite(cosine).all():
            raise ValueError("Incomplete or undefined output")
        arrays[arm], cosines[arm] = risk, cosine
        # The range was predefined for the toy: S indices4--29, B7 excluded none.
        averaged = risk[:, 4:30, :].mean(axis=1)
        for restart in range(10):
            for j, multiplier in enumerate(noise):
                restart_rows.append({"arm": arm, "restart": restart + 1,
                                     "noise_multiplier": multiplier,
                                     "mean_error_over_predefined_26_sparsities": averaged[restart, j]})
        for j, multiplier in enumerate(noise):
            arm_rows.append({"arm": arm, "noise_multiplier": multiplier,
                             "mean_error": float(averaged[:, j].mean()),
                             "sd_across_10_restart_means": float(averaged[:, j].std(ddof=1)),
                             "models": 260, "restart_units": 10})
        for i, sparsity in enumerate(sparsities):
            for j, multiplier in enumerate(noise):
                grid_rows.append({"arm": arm, "sparsity_index": i, "sparsity": sparsity,
                                  "noise_multiplier": multiplier, "mean_error": float(risk[:, i, j].mean()),
                                  "sd_across_restarts": float(risk[:, i, j].std(ddof=1)),
                                  "mean_cosine": float(cosine[:, i].mean()),
                                  "cosine_sd_across_restarts": float(cosine[:, i].std(ddof=1))})
    contrasts = []
    for left, right in (("adversarial", "standard"), ("penalty", "standard"), ("adversarial", "penalty")):
        for j, multiplier in enumerate(noise):
            left_means = arrays[left][:, 4:30, j].mean(axis=1)
            right_means = arrays[right][:, 4:30, j].mean(axis=1)
            difference = left_means.mean() - right_means.mean()
            va = left_means.var(ddof=1) / len(left_means)
            vb = right_means.var(ddof=1) / len(right_means)
            standard_error = np.sqrt(va + vb)
            degrees = (va + vb) ** 2 / (va ** 2 / (len(left_means) - 1)
                                      + vb ** 2 / (len(right_means) - 1))
            half_width = t.ppf(0.975, degrees) * standard_error
            contrasts.append({"contrast": f"{left} minus {right}", "noise_multiplier": multiplier,
                              "difference_in_mean_incorrect_concepts": float(difference),
                              "welch_95_interval": [float(difference - half_width),
                                                    float(difference + half_width)],
                              "welch_degrees_of_freedom": float(degrees),
                              "standard_error": float(standard_error),
                              "units_per_arm": 10,
                              "unit": "Restart mean over predefined sparsity indices 4--29"})
    cosine_summary = [{"arm": arm, "mean_over_predefined_range": float(c[:, 4:30].mean()),
                       "sd_across_restart_means": float(c[:, 4:30].mean(axis=1).std(ddof=1))}
                      for arm, c in cosines.items()]
    summary = {"status": "completed_descriptive_A2_readouts", "models": 900,
               "samples_per_model": settings["samples"], "noise_conditions": noise,
               "superposition_indices": list(range(4, 30)), "arm_means": arm_rows,
               "contrasts": contrasts, "cosine_summary": cosine_summary,
               "limits": "Descriptive readouts, not a new registered pass/fail decision. "
                         "MC errors integrate inputs/noise; plotted SD is variation across ten trained restarts. "
                         "Noise sigma uses each model's own matched mean norm, not equal absolute noise. "
                         "Cosine summaries use each model's original stored set, which can differ across arms."}
    summary["contrast_inference"] = (
        "Post-result Welch 95% intervals across ten restart means per arm; not a new registered "
        "decision rule or paired test. Standard is lower than each other arm at every noise "
        "level; adversarial-minus-penalty intervals include zero at every level. "
        "No separation of those two arms is established, and this is not evidence of equivalence."
    )
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(HERE / "model_readouts.csv", model_rows)
    write_csv(HERE / "sparsity_readouts.csv", grid_rows)
    write_csv(HERE / "restart_readouts.csv", restart_rows)
    write_csv(HERE / "arm_summary.csv", arm_rows)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Energy-matched toy detector error (100 concepts): means and restart SD", fontsize=13)
    for j, (axis, multiplier) in enumerate(zip(axes.flat, noise, strict=True)):
        for arm in ARMS:
            values = arrays[arm][:, :, j]
            mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
            axis.plot(sparsities, mean, label=arm, color=COLORS[arm])
            axis.fill_between(sparsities, mean - sd, mean + sd, alpha=0.12, color=COLORS[arm])
        axis.axvline(sparsities[4], color=".5", linestyle=":", linewidth=1)
        axis.set_title(f"Relative coordinate noise = {multiplier:g}")
        axis.set_xlabel("Training sparsity S")
        axis.set_ylabel("Incorrect concepts / example")
        axis.set_ylim(bottom=0)
    axes.flat[0].legend()
    fig.savefig(HERE / "energy_matched_detection_error.png", dpi=180)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for arm in ARMS:
        mean, sd = cosines[arm].mean(axis=0), cosines[arm].std(axis=0, ddof=1)
        axis.plot(sparsities, mean, label=arm, color=COLORS[arm])
        axis.fill_between(sparsities, mean - sd, mean + sd, color=COLORS[arm], alpha=0.12)
    axis.axvline(sparsities[4], color=".5", linestyle=":", linewidth=1)
    axis.set(xlabel="Training sparsity S", ylabel="Mean cosine over each model's original stored set",
             title="Original-weight geometry; bands are SD across ten restarts")
    axis.legend()
    fig.savefig(HERE / "feature_alignment.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"arm_means": arm_rows, "contrasts": contrasts, "cosine_summary": cosine_summary}, indent=2))


if __name__ == "__main__":
    main()
