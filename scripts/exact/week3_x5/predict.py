"""Prepare an A4 forecast from scale-1 artifacts only; never read P5 targets.

Input per seed: NPZ with activations [rows,d], encoder_weight [K,d],
encoder_bias [K]. Uses the published tied SAE's lack of decoder bias.
The nonlinear predictor is a diagonal-Gram sparse-coding approximation;
it is exact only for the different fixed-orthogonal-decoder problem derived
in derivation.tex, not for a learned overcomplete tied SAE.
"""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def effective_count(means):
    mass = float(np.sum(means))
    if mass <= 0:
        return None
    q = means[means > 0] / mass
    return float(np.exp(-np.sum(q * np.log(q))))


def predict_arrays(X, weight, bias, cfg):
    X = np.asarray(X, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    if X.ndim != 2 or weight.ndim != 2 or bias.shape != (weight.shape[0],):
        raise ValueError("Require X[rows,d], weight[K,d], bias[K]")
    N, d = X.shape
    K, wd = weight.shape
    if not N or d != wd or not K:
        raise ValueError("Empty or incompatible arrays")
    if not all(np.all(np.isfinite(a)) for a in (X, weight, bias)):
        raise ValueError("Nonfinite input")
    q = np.sum(weight * weight, axis=1)
    good = q > 0
    threshold = np.full(K, np.inf)
    threshold[good] = cfg["l1_lambda"] * d / (2 * K * q[good])
    scales = np.asarray(cfg["scales"], dtype=np.float64)
    if np.any(scales <= 0) or not np.any(scales == 1):
        raise ValueError("Need positive scales including 1")
    means = np.zeros((len(scales), K))
    actual_means = np.zeros(K)
    for start in range(0, N, cfg["row_batch_size"]):
        projections = X[start : start + cfg["row_batch_size"]] @ weight.T
        actual_means += np.maximum(projections + bias, 0).sum(axis=0)
        coefficients = np.zeros_like(projections)
        coefficients[:, good] = projections[:, good] / q[good]
        for j, c in enumerate(scales):
            means[j] += np.maximum(c * coefficients - threshold, 0).sum(axis=0)
    means /= N
    actual_means /= N
    counts = [effective_count(m) for m in means]
    actual_count = effective_count(actual_means)
    base_prediction = counts[list(scales).index(1)]
    error = (
        None
        if actual_count is None or base_prediction is None
        else abs(base_prediction - actual_count) / actual_count
    )
    diag2 = float(np.sum(q * q))
    total2 = float(np.sum((weight.T @ weight) ** 2))
    offdiag_ratio = (
        None if diag2 == 0 else float(np.sqrt(max(0, total2 - diag2) / diag2))
    )
    return {
        "rows": N,
        "input_dim": d,
        "dictionary_dim": K,
        "model": "fixed-dictionary diagonal-Gram nonnegative sparse-coding approximation",
        "actual_scale1_tied_relu_count": actual_count,
        "predictions": [
            {"scale": float(c), "predicted_count": f}
            for c, f in zip(scales, counts, strict=True)
        ],
        "baseline_relative_error": error,
        "baseline_gate_passed": error is not None
        and error <= cfg["baseline_relative_tolerance"],
        "gram_offdiagonal_over_diagonal_frobenius_ratio": offdiag_ratio,
        "can_be_mutually_orthogonal": K <= d,
        "numerically_orthogonal": offdiag_ratio is not None
        and offdiag_ratio <= cfg["orthogonality_diagnostic_tolerance"],
        "zero_dictionary_columns": int(np.sum(~good)),
        "bias_role": "Used to compute actual c=1 tied-ReLU count; future learned biases are not known or forecast exactly.",
        "exact_real_sae_prediction": False,
    }


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "settings.json")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if len(args.baseline) != cfg["required_baselines"]:
        raise ValueError(
            f"Need {cfg['required_baselines']} c=1 baseline artifacts, one per declared SAE seed"
        )
    reports = []
    for path in args.baseline:
        with np.load(path, allow_pickle=False) as data:
            report = predict_arrays(
                data["activations"], data["encoder_weight"], data["encoder_bias"], cfg
            )
            if "decoder_bias" in data and np.any(data["decoder_bias"] != 0):
                raise ValueError(
                    "Nonzero decoder bias is not the stated published tied SAE"
                )
        report.update(baseline_path=str(path.resolve()), baseline_sha256=sha(path))
        reports.append(report)
    passed = all(x["baseline_gate_passed"] for x in reports)
    means = []
    for j, c in enumerate(cfg["scales"]):
        fs = [r["predictions"][j]["predicted_count"] for r in reports]
        means.append(
            {
                "scale": c,
                "mean_predicted_count": None
                if any(f is None for f in fs)
                else float(np.mean(fs)),
            }
        )
    result = {
        "created_utc": dt.datetime.now(dt.UTC).isoformat(),
        "status": "forecast_prepared_pending_prospective_timing_confirmation"
        if passed
        else "baseline_gate_failed_keep_failure_no_applicable_forecast_claim",
        "prospective_eligibility": "Requires external confirmation and a Git commit before any other-scale P5 fit or target inspection; file timestamp alone does not establish this.",
        "code_sha256": sha(Path(__file__)),
        "settings": cfg,
        "settings_sha256": sha(args.config),
        "baseline_reports": reports,
        "mean_predictions": means,
        "forecast_tolerance": "All c=.5,2,4 mean counts must be within 5% of precommitted mean predictions; proposed convention, must be registered before P5.",
        "target_results_read": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(result["status"])


if __name__ == "__main__":
    main()
