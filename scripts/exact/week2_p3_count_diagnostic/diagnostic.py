"""Portable, local P3 dictionary diagnostic; Torch is imported only for data/fits.

The retained panel is explanatory and does not change P3's failed gate.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from iuha.config import ROOT, load


def settings():
    return load()["exact"]["week2_p3_count_diagnostic"]


def identifier(case):
    return f"s{case['index']:02d}_r{case['restart']:02d}"


def load_checkpoint(path, case):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != case["sha256"]:
        raise ValueError("Checkpoint SHA256 does not match the registered case")
    archive = np.load(path, allow_pickle=False)
    job = json.loads(str(archive["job"]))
    expected = {
        "arm": "standard",
        "sparsity_index": case["index"],
        "sparsity": case["sparsity"],
        "restart": case["restart"],
    }
    if job != expected:
        raise ValueError(
            f"Checkpoint metadata mismatch: {job!r}, expected {expected!r}"
        )
    w = archive["w"]
    if w.shape != (20, 100):
        raise ValueError("Expected the registered 20 by 100 toy checkpoint")
    return w


def codes(w, sparsity, seed, cfg):
    import torch

    torch.set_num_threads(cfg["torch_threads"])
    torch.manual_seed(seed)
    n, batch = cfg["fit_rows"], cfg["batch_size"]
    rows = []
    for _ in range((n + batch - 1) // batch):
        amplitudes = torch.rand(batch, w.shape[1])
        present = torch.rand(batch, w.shape[1]) > sparsity
        rows.append(amplitudes * present.float())
    return torch.cat(rows)[:n] @ torch.from_numpy(w.copy()).T


def effective_count(totals):
    totals = np.asarray(totals, dtype=float)
    if (
        totals.ndim != 1
        or not np.isfinite(totals).all()
        or (totals < 0).any()
        or totals.sum() <= 0
    ):
        raise ValueError("Atom totals must be finite, nonnegative and nonzero")
    p = totals / totals.sum() + 1e-10
    p /= p.sum()
    entropy = -float(np.sum(p * np.log(p)))
    return float(np.exp(entropy)), entropy


def positive_normal_mean(mean, variance):
    mean, variance = np.broadcast_arrays(
        np.asarray(mean, float), np.asarray(variance, float)
    )
    if (variance < -1e-12).any():
        raise ValueError("Negative projected variance")
    std = np.sqrt(np.maximum(variance, 0))
    result = np.maximum(mean, 0)
    live = std > 0
    z = mean[live] / std[live]
    result[live] = std[live] * np.exp(-z * z / 2) / np.sqrt(2 * np.pi) + mean[
        live
    ] * ndtr(z)
    return np.maximum(result, 0)


def input_moments(w, sparsity):
    p = 1 - sparsity
    w = np.asarray(w, float)
    return (p / 2) * w.sum(axis=1), (p / 3 - p * p / 4) * (w @ w.T)


def moment_summary(mean, covariance):
    eigen = np.linalg.eigvalsh(covariance)
    mass = np.maximum(eigen, 0) / eigen.sum()
    live = mass > 0
    return {
        "mean_energy_fraction": float(
            mean @ mean / (mean @ mean + np.trace(covariance))
        ),
        "covariance_entropy_rank": float(
            np.exp(-np.sum(mass[live] * np.log(mass[live])))
        ),
        "largest_covariance_eigenvalue_fraction": float(mass.max()),
    }


def gaussian_counts(mean, covariance, a, b, dictionary_size):
    m = len(mean)
    sigma = np.sqrt(np.trace(covariance) / m)
    r = np.linalg.norm(mean)
    masses = np.zeros(dictionary_size)
    masses[:2] = positive_normal_mean(np.array([r, -r]), sigma * sigma)
    masses[2 : 2 * m] = sigma / np.sqrt(2 * np.pi)
    projected_mean = a @ mean + b
    projected_var = np.einsum("ij,jk,ik->i", a, covariance, a)
    return {
        "aligned_ideal_count": effective_count(masses)[0],
        "actual_dictionary_count": effective_count(
            positive_normal_mean(projected_mean, projected_var)
        )[0],
    }


def summarize(w, a, b, h, heldout, case, cfg):
    w = np.asarray(w, dtype=float)
    h, heldout, a, b = (np.asarray(x, float) for x in (h, heldout, a, b))
    z = np.maximum(h @ a.T + b, 0)
    totals = z.sum(axis=0)
    count, entropy = effective_count(totals)
    active = np.flatnonzero(totals > 0)
    unit = a[active] / np.linalg.norm(a[active], axis=1, keepdims=True)
    gram = unit @ unit.T
    np.fill_diagonal(gram, np.inf)
    nearest = gram.argmin(axis=1)
    pairs = [(i, j) for i, j in enumerate(nearest) if i < j and nearest[j] == i]
    strong = [(i, j) for i, j in pairs if gram[i, j] < cfg["opposite_cosine"]]
    representatives = unit[[i for i, _ in strong]]
    pg = representatives @ representatives.T
    off = pg[~np.eye(len(pg), dtype=bool)]
    stored = np.linalg.norm(w, axis=0) >= cfg["stored_norm"]
    source = w[:, stored] / np.linalg.norm(w[:, stored], axis=0)
    alignment = np.max(np.abs(source.T @ unit.T), axis=1)
    mean = h.mean(axis=0)
    centered = h - mean
    covariance = centered.T @ centered / len(h)
    exact_mean, exact_covariance = input_moments(w, case["sparsity"])
    mass = np.sort(totals / totals.sum())[::-1]
    dominant = a[int(totals.argmax())]
    test_z = np.maximum(heldout @ a.T + b, 0)
    mse = float(np.mean((test_z @ a - heldout) ** 2))
    return {
        "count": count,
        "entropy": entropy,
        "active_atoms": len(active),
        "stored_source_columns": int(stored.sum()),
        "strong_opposite_pairs": len(strong),
        "mutual_minimum_cosine_pairs": len(pairs),
        "strong_pair_cosines": [float(gram[i, j]) for i, j in strong],
        "maximum_cross_pair_absolute_cosine": float(np.abs(off).max())
        if len(off)
        else None,
        "source_alignment_mean": float(alignment.mean()),
        "source_alignment_max": float(alignment.max()),
        "source_columns_above_09": int((alignment >= 0.9).sum()),
        "largest_atom_activity_share": float(mass[0]),
        "largest_five_activity_share": float(mass[:5].sum()),
        "dominant_atom_mean_alignment": float(
            abs(dominant @ mean) / (np.linalg.norm(dominant) * np.linalg.norm(mean))
        ),
        "train_mse": float(np.mean((z @ a - h) ** 2)),
        "heldout_mse": mse,
        "heldout_fvu": mse / float(np.mean((heldout - heldout.mean(axis=0)) ** 2)),
        "active_norm_min": float(np.linalg.norm(a[active], axis=1).min()),
        "active_norm_max": float(np.linalg.norm(a[active], axis=1).max()),
        "active_bias_min": float(b[active].min()),
        "active_bias_max": float(b[active].max()),
        "sample_moments": moment_summary(mean, covariance),
        "exact_input_moments": moment_summary(exact_mean, exact_covariance),
        "gaussian_reference": gaussian_counts(
            mean, covariance, a, b, cfg["dictionary_size"]
        ),
        "exact_moment_gaussian_reference": gaussian_counts(
            exact_mean, exact_covariance, a, b, cfg["dictionary_size"]
        ),
    }


def summary_check(summary):
    if summary.get("cases"):
        cases = summary["cases"]
    elif summary.get("fits"):
        grouped = {}
        for fit in summary["fits"]:
            grouped.setdefault((fit["index"], fit["restart"]), []).append(fit)
        cases = [{"fits": fits} for fits in grouped.values()]
    else:
        raise ValueError("Summary has no cases or fits")
    for case in cases:
        if not case.get("fits"):
            raise ValueError("Case has no recorded fits")
        for fit in case["fits"]:
            if not np.isfinite(fit["count"]) or not 1 <= fit["count"] <= 200:
                raise ValueError("Invalid effective count")
            if "entropy" in fit and abs(np.log(fit["count"]) - fit["entropy"]) > 1e-12:
                raise ValueError("Count and entropy disagree")
            if not 0 <= fit["heldout_fvu"] or not np.isfinite(fit["heldout_fvu"]):
                raise ValueError("Invalid held-out FVU")
            if (
                "heldout_fvu_percent" in fit
                and abs(100 * fit["heldout_fvu"] - fit["heldout_fvu_percent"]) > 1e-10
            ):
                raise ValueError("FVU percentage disagrees")
    return {
        "status": "summary_internal_checks_pass",
        "cases": len(cases),
        "fits": sum(len(c["fits"]) for c in cases),
        "limitation": "Checks summary consistency only; no dictionary/data replay.",
    }


def source_module(out, cfg):
    raw = subprocess.check_output(
        ["git", "show", f"{cfg['source_commit']}:{cfg['source_path']}"], cwd=ROOT
    )
    if hashlib.sha256(raw).hexdigest() != cfg["source_sha256"]:
        raise ValueError("Pinned count source SHA256 mismatch")
    path = out / "count_source.py"
    path.write_bytes(raw)
    spec = importlib.util.spec_from_file_location("p3_count_source", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_case_record(folder, case, fits, cfg):
    """Write the same provenance/schema consumed by retained-dictionary replay."""
    record = {
        "checkpoint_sha256": case["sha256"],
        "count_source_sha256": cfg["source_sha256"],
        "original_model": {"stored_count": fits[0]["stored_source_columns"]},
        "comparison_status": "fresh reproduction; not compared with original P3 fits",
        "fits": [dict(f, original_fit=None) for f in fits],
    }
    (folder / "diagnostic.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def fit_cases(checkpoint_dir, out, cfg):
    import torch

    out.mkdir(parents=True, exist_ok=True)
    module = source_module(out, cfg)
    report = {
        "status": "completed_selected_explanatory_cases",
        "cases": [],
        "source_sha256": cfg["source_sha256"],
        "torch": torch.__version__,
    }
    for case in cfg["cases"]:
        w = load_checkpoint(checkpoint_dir / case["filename"], case)
        h = codes(w, case["sparsity"], cfg["input_seed_offset"] + case["restart"], cfg)
        test = codes(
            w, case["sparsity"], cfg["holdout_seed_offset"] + case["restart"], cfg
        )
        folder = out / identifier(case)
        folder.mkdir(exist_ok=True)
        result = dict(case, fits=[])
        for seed in cfg["sae_seeds"]:
            rows = module.draw_fit_rows(h.unsqueeze(-1), cfg["fit_rows"], seed)
            sae, record = module.fit_autoencoder(
                rows,
                cfg["dictionary_size"],
                seed,
                module.AEConfig(),
                torch.device("cpu"),
                print,
            )
            a = sae.encoder.weight.detach().numpy().copy()
            b = sae.encoder.bias.detach().numpy().copy()
            np.savez(folder / f"sae_seed{seed}.npz", encoder_weight=a, encoder_bias=b)
            result["fits"].append(
                dict(
                    seed=seed,
                    fit=record,
                    **summarize(w, a, b, h.numpy(), test.numpy(), case, cfg),
                )
            )
        write_case_record(folder, case, result["fits"], cfg)
        report["cases"].append(result)
        (out / "manifest.json").write_text(json.dumps({"cases": [
            {"index": c["index"], "restart": c["restart"], "directory": identifier(c)}
            for c in report["cases"]
        ]}, indent=2) + "\n")
        (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    cfg = settings()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--checkpoint-dir", type=Path, required=True)
    fit.add_argument(
        "--out", type=Path, default=ROOT / "results/week2_p3_count_diagnostic"
    )
    check = sub.add_parser("summary-check")
    check.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        report = fit_cases(args.checkpoint_dir, args.out, cfg)
        print(json.dumps(summary_check(report)))
    else:
        print(json.dumps(summary_check(json.loads(args.summary.read_text()))))


if __name__ == "__main__":
    main()
