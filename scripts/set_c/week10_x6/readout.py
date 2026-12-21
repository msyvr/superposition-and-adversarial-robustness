"""Optional X6 descriptive check. No fitting, sign classification or pooling over networks."""

import json
import math
import statistics
import sys
from pathlib import Path


def require(ok):
    if not ok:
        raise ValueError("Incomplete or inconsistent X6 records")


def readout(read):
    require(
        read("completed") == {"status": "COMPLETE", "count_fits": 12, "topk_fits": 36}
    )
    values = {}
    seeds = [1001, 1002]
    history = []
    for label in ["CL", "NCL"]:
        for mode in ["raw", "rescale", "standardize"]:
            key = f"{label}_{mode}"
            for s in seeds:
                c = read(f"{key}_count_seed{s}")
                require(
                    (
                        c["seed"],
                        c["images"],
                        c["channels"],
                        c["positions"],
                        c["transform"]["condition"],
                    )
                    == (s, 5000, 256, 1, mode)
                )
                require(
                    1 <= c["count"] <= 1024.000001
                    and math.isclose(math.log(c["count"]), c["entropy"], abs_tol=1e-9)
                )
                values[label, mode, "count", s] = c["count"]
            r = read(key + "_topk")
            require(
                r["condition"] == mode
                and r["seeds"] == seeds
                and r["rows"] == 5000
                and len(r["fits"]) == 6
            )
            for k in [8, 16, 32]:
                for s in seeds:
                    (v,) = [v for v in r["fits"] if (v["seed"], v["k"]) == (s, k)]
                    fit = v["fit"]
                    loss = fit["epoch_losses"]
                    require(
                        (
                            fit["k"],
                            fit["seed"],
                            fit["rows"],
                            fit["n_latents"],
                            fit["epochs_run"],
                        )
                        == (k, s, 5000, 2048, 50)
                    )
                    require(
                        len(loss) == 50
                        and all(math.isfinite(z) and z > 0 for z in loss)
                    )
                    require(
                        math.isfinite(v["error"])
                        and v["error"] >= 0
                        and 0 <= v["dead_latents"] <= 2048
                    )
                    history.append(
                        [
                            label,
                            mode,
                            k,
                            s,
                            v["dead_latents"] / 2048,
                            1 - loss[-1] / loss[40],
                        ]
                    )
                    values[label, mode, k, s] = v["error"]
                require(
                    math.isclose(
                        statistics.mean(values[label, mode, k, s] for s in seeds),
                        r["error"][str(k)],
                        abs_tol=1e-10,
                    )
                )
    rows = []
    for mode in ["raw", "rescale", "standardize"]:
        for metric in ["count", 8, 16, 32]:
            delta = [
                values["NCL", mode, metric, s] - values["CL", mode, metric, s]
                for s in seeds
            ]
            rows.append(
                {
                    "mode": mode,
                    "metric": metric,
                    "NCL_minus_CL": delta,
                    "mean_delta": statistics.mean(delta),
                }
            )
    return {
        "scope": "Single checkpoint pair. Seed order 1001,1002. Descriptive only.",
        "rows": rows,
        "diagnostic_fields": [
            "model",
            "condition",
            "k",
            "seed",
            "dead_fraction",
            "loss_decline_41_50",
        ],
        "diagnostics": history,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            readout(
                lambda k: json.loads((Path(sys.argv[1]) / (k + ".json")).read_text())
            ),
            indent=2,
            allow_nan=False,
        )
    )
