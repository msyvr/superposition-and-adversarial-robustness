"""Replay saved retained dictionaries without fitting; output only ignored run files.

Manifest format: {"cases":[{"index":7,"restart":6,"directory":"path/to/s07_r06"}, ...]}.
Each directory contains diagnostic.json and sae_seed1001/1002.npz from the
original retained runs. Relative paths are resolved against the manifest.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import diagnostic as producer
import numpy as np

from iuha.config import ROOT


def independent_forward(h, a, b):
    """Scalar entropy accumulation and a separate einsum forward route."""
    latent = np.maximum(np.einsum("nc,dc->nd", h, a) + b, 0)
    reconstruction = np.einsum("nd,dc->nc", latent, a)
    totals = np.sum(latent, axis=0, dtype=np.float64)
    probabilities = totals / math.fsum(totals) + 1e-10
    probabilities /= math.fsum(probabilities)
    entropy = -math.fsum(float(p) * math.log(float(p)) for p in probabilities)
    return {
        "count": math.exp(entropy),
        "entropy": entropy,
        "totals": totals,
        "mse": float(np.mean((reconstruction - h) ** 2)),
    }


def check_geometry(w, a, totals, summary, cfg):
    w = np.asarray(w, dtype=float)
    active = [i for i in range(len(a)) if totals[i] > 0]
    unit = np.array([a[i] / math.sqrt(float(a[i] @ a[i])) for i in active])
    cosines = np.array([[float(x @ y) for y in unit] for x in unit])
    np.fill_diagonal(cosines, np.inf)
    nearest = cosines.argmin(axis=1)
    strong = [
        (i, int(j))
        for i, j in enumerate(nearest)
        if i < j and nearest[j] == i and cosines[i, j] < cfg["opposite_cosine"]
    ]
    stored = [
        j for j in range(w.shape[1]) if np.linalg.norm(w[:, j]) >= cfg["stored_norm"]
    ]
    alignment = [
        max(abs(float(w[:, j] @ u)) / np.linalg.norm(w[:, j]) for u in unit)
        for j in stored
    ]
    assert len(active) == summary["active_atoms"]
    assert len(strong) == summary["strong_opposite_pairs"]
    assert len(stored) == summary["stored_source_columns"]
    assert abs(np.mean(alignment) - summary["source_alignment_mean"]) < 1e-12
    assert sum(v >= 0.9 for v in alignment) == summary["source_columns_above_09"]


def replay(manifest_path, checkpoint_dir, out, cfg):
    manifest = json.loads(manifest_path.read_text())
    entries = {(c["index"], c["restart"]): c for c in manifest["cases"]}
    expected = {(c["index"], c["restart"]) for c in cfg["cases"]}
    if set(entries) != expected:
        raise ValueError("Manifest must contain exactly the configured cases")
    report = {
        "status": "independently_replayed_retained_panel",
        "cases": [],
        "source_sha256": cfg["source_sha256"],
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "limits": "Selected explanatory cases; no new fits; original P3 gate remains failed. Gaussian references are post-hoc approximations.",
    }
    discrepancies = []
    private_inputs = []
    for case in cfg["cases"]:
        entry = entries[(case["index"], case["restart"])]
        folder = Path(entry["directory"])
        if not folder.is_absolute():
            folder = manifest_path.parent / folder
        original = json.loads((folder / "diagnostic.json").read_text())
        if original["checkpoint_sha256"] != case["sha256"]:
            raise ValueError("Saved run checkpoint provenance disagrees")
        if original["count_source_sha256"] != cfg["source_sha256"]:
            raise ValueError("Saved run count source provenance disagrees")
        w = producer.load_checkpoint(checkpoint_dir / case["filename"], case)
        h = (
            producer.codes(
                w, case["sparsity"], cfg["input_seed_offset"] + case["restart"], cfg
            )
            .numpy()
            .astype(float)
        )
        test = (
            producer.codes(
                w, case["sparsity"], cfg["holdout_seed_offset"] + case["restart"], cfg
            )
            .numpy()
            .astype(float)
        )
        mean_h = h.mean(axis=0)
        centered_h = h - mean_h
        exact_mean_h, exact_cov_h = producer.input_moments(w, case["sparsity"])
        private_inputs.append(
            {
                "index": case["index"],
                "restart": case["restart"],
                "mean_vector": mean_h.tolist(),
                "covariance": (centered_h.T @ centered_h / len(h)).tolist(),
                "exact_mean_vector": exact_mean_h.tolist(),
                "exact_covariance": exact_cov_h.tolist(),
            }
        )
        result = dict(case, original_model=original["original_model"], fits=[])
        for seed in cfg["sae_seeds"]:
            saved = np.load(folder / f"sae_seed{seed}.npz", allow_pickle=False)
            a, b = (saved[k].astype(float) for k in ["encoder_weight", "encoder_bias"])
            summary = producer.summarize(w, a, b, h, test, case, cfg)
            checked = independent_forward(h, a, b)
            test_checked = independent_forward(test, a, b)
            old = next(f for f in original["fits"] if f["seed"] == seed)
            error = abs(summary["count"] - old["count"])
            if (
                error >= 1e-5
                or abs(summary["heldout_fvu"] - old["heldout_fvu"]) >= 1e-6
            ):
                raise ValueError(
                    "Retained output does not reproduce the original saved run"
                )
            assert abs(checked["count"] - summary["count"]) < 1e-10
            assert abs(checked["mse"] - summary["train_mse"]) < 1e-12
            assert abs(test_checked["mse"] - summary["heldout_mse"]) < 1e-12
            check_geometry(w, a, checked["totals"], summary, cfg)
            # Independent standard input-law moments and covariance entropy rank.
            p = 1 - case["sparsity"]
            mean = np.array([p / 2 * math.fsum(float(x) for x in row) for row in w])
            covariance = (
                (p / 3 - p * p / 4) * np.asarray(w, float) @ np.asarray(w, float).T
            )
            eigen = np.linalg.eigvalsh(covariance)
            probabilities = eigen / eigen.sum()
            rank = math.exp(
                -math.fsum(float(v) * math.log(float(v)) for v in probabilities)
            )
            assert (
                abs(rank - summary["exact_input_moments"]["covariance_entropy_rank"])
                < 1e-10
            )
            fraction = float(mean @ mean / (mean @ mean + np.trace(covariance)))
            assert (
                abs(fraction - summary["exact_input_moments"]["mean_energy_fraction"])
                < 1e-10
            )
            result["fits"].append(
                dict(
                    seed=seed,
                    original_fit=old.get("original_fit"),
                    retained_dictionary_sha256=hashlib.sha256(
                        (folder / f"sae_seed{seed}.npz").read_bytes()
                    ).hexdigest(),
                    **summary,
                )
            )
            discrepancies.append(error)
        report["cases"].append(result)
    out.mkdir(parents=True, exist_ok=True)
    producer.summary_check(report)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    verification = {
        "status": "verified",
        "cases": len(report["cases"]),
        "fits": len(discrepancies),
        "max_count_difference_from_original_producer": max(discrepancies),
        "no_fitting_performed": True,
    }
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    (out / "input_moments.json").write_text(
        json.dumps({"cases": private_inputs}, indent=2) + "\n"
    )
    return verification


def main():
    cfg = producer.settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/week2_p3_count_diagnostic"
    )
    args = parser.parse_args()
    print(json.dumps(replay(args.manifest, args.checkpoint_dir, args.out, cfg)))


if __name__ == "__main__":
    main()
