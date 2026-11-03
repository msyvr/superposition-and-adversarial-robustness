"""Describe uncertainty of the saved five paired c=3 counts, without refitting."""

import hashlib
import json
import math
import statistics
from pathlib import Path

from scipy.stats import t

HERE = Path(__file__).resolve().parent


def main():
    source = HERE / "c3_outcome.json"
    saved = json.loads(source.read_text())
    pairs = saved["paired_seed_residuals"]
    if sorted(row["seed"] for row in pairs) != list(range(1001, 1006)):
        raise ValueError("Expected all five locked SAE seeds")
    # Each pair uses its OWN reference denominator, unlike the original
    # mean-count gate, whose denominator is the mean of the references.
    values = [100 * (row["target_count"] - row["reference_count"]) / row["reference_count"]
              for row in pairs]
    mean = statistics.mean(values)
    standard_error = statistics.stdev(values) / math.sqrt(len(values))
    critical = float(t.ppf(0.975, len(values) - 1))
    interval = [mean - critical * standard_error, mean + critical * standard_error]
    result = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "analysis": "Post-result descriptive paired Student t interval, not a new decision rule",
        "unit": "SAE seed on one fixed CNN checkpoint/layer; not independent CNNs",
        "paired_percent_definition": "100 * (target_i - reference_i) / reference_i",
        "n_pairs": len(values), "degrees_of_freedom": len(values) - 1,
        "paired_percent_values": values, "mean_paired_percent": mean,
        "standard_error_percent": standard_error, "t_critical_975": critical,
        "paired_percent_95_t_interval": interval,
        "interval_contained_in_plus_minus_5_percent": interval[0] >= -5 and interval[1] <= 5,
        "original_mean_count_error_percent": 100 * saved["absolute_relative_error"],
        "original_mean_count_gate_passed": saved["passed"],
        "interpretation": "Mean-count criterion passes; this interval does not establish "
                          "agreement confined to +/-5%. Approximate t inference uses five "
                          "seed pairs and does not quantify CNN-to-CNN uncertainty.",
    }
    (HERE / "c3_uncertainty.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
