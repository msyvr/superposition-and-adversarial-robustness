"""Week2 A1 fixed constructed cases. No training or arm comparisons."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

from iuha.config import ROOT, load

HERE = Path(__file__).resolve().parent


def readouts(w: np.ndarray, cfg: dict) -> dict:
    m, n = w.shape
    g = w.T @ w
    q = np.diag(g).copy()
    energy = float(q.sum())
    off = g.copy()
    np.fill_diagonal(off, 0)
    raw = float(np.sum(off * off) / (n * (n - 1)))
    rownorm = np.linalg.norm(g, axis=1)
    M = np.divide(q, rownorm, out=np.full(n, np.nan), where=rownorm > 0)
    stored = np.sqrt(q) >= cfg["stored_norm"]
    return {
        "energy": energy,
        "fpd": energy / m,
        "squared_dot_interference": raw,
        "fixed_energy_interference": raw / (energy / n) ** 2,
        "column_norms": np.sqrt(q).tolist(),
        "worst_case_cosines": [None if np.isnan(x) else float(x) for x in M],
        "stored_count": int(stored.sum()),
        "cosine_mean_over_nonzero_columns": float(np.nanmean(M)),
        "cosine_mean_over_currently_stored": float(np.mean(M[stored]))
        if stored.any()
        else None,
    }


def weakest_stored(w, cfg):
    norm = np.linalg.norm(w, axis=0)
    eligible = np.flatnonzero(norm >= cfg["stored_norm"])
    minimum = norm[eligible].min()
    return int(
        eligible[
            np.flatnonzero(
                np.abs(norm[eligible] - minimum) <= cfg["drop_tie_tolerance"]
            )[0]
        ]
    )


def rotate_toy(w, cfg):
    stored = np.flatnonzero(np.linalg.norm(w, axis=0) >= cfg["stored_norm"])
    q = np.linalg.norm(w[:, stored], axis=0)
    m, _n = w.shape
    fixed = w.copy()
    fixed[:, stored] = 0
    t0 = fixed @ fixed.T
    start = w[:, stored].copy()
    energy = float(np.sum(w * w))
    lower = energy**2 / m

    def objective(flat):
        z = flat.reshape(m, len(stored))
        norms = np.linalg.norm(z, axis=0)
        u = z / norms
        a = u * q
        t = t0 + a @ a.T
        value = float(np.sum(t * t))
        grad_a = 4 * t @ a
        grad = (grad_a - u * np.sum(u * grad_a, axis=0)) * (q / norms)
        return value, grad.ravel()

    fit = minimize(
        objective,
        start.ravel(),
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": cfg["rotation_max_iterations"],
            "ftol": 1e-15,
            "gtol": 1e-10,
            "maxls": 40,
        },
    )
    z = fit.x.reshape(start.shape)
    result = w.copy()
    result[:, stored] = z / np.linalg.norm(z, axis=0) * q
    fp = float(np.sum((result @ result.T) ** 2))
    gap = (fp - lower) / max(1, lower)
    return result, {
        "method": "deterministic_norm_preserving_LBFGSB",
        "optimizer_success": bool(fit.success),
        "message": str(fit.message),
        "iterations": int(fit.nit),
        "frame_potential": fp,
        "universal_frame_potential_lower_bound": lower,
        "relative_lower_bound_gap": gap,
        "near_lower_bound": bool(gap <= cfg["rotation_relative_gap_tolerance"]),
        "claim": "numerical feasible solution and lower-bound gap, not an exact global-optimum proof",
    }


def variants(base, rotated, cfg):
    drop = weakest_stored(base, cfg)
    dropped = base.copy()
    dropped[:, drop] = 0
    return {
        "base": base,
        "scale": cfg["scale_factor"] * base,
        "rotation": rotated,
        "drop": dropped,
    }, drop


def exact_binary_risk(w, states, probs, sigma, cfg):
    norms = np.linalg.norm(w, axis=0)
    keep = norms > 0
    directions = w[:, keep] / norms[keep]
    scores = states @ w.T @ directions
    margin = (2 * states[:, keep] - 1) * (
        scores - cfg["threshold_fraction"] * norms[keep]
    )
    risk = float(probs @ ndtr(-margin / sigma).sum(axis=1))
    return risk + float(probs @ states[:, ~keep].sum(axis=1))


def sampled_risks(codes, cfg):
    count = cfg["toy_sample_count"]
    n = next(iter(codes.values())).shape[1]
    m = next(iter(codes.values())).shape[0]
    rng = np.random.default_rng(cfg["toy_data_noise_seed"])
    presence = rng.random((count, n)) >= cfg["toy_sparsity"]
    x = presence * rng.random((count, n))
    noise = rng.standard_normal((count, m))
    out = {}
    for key, w in codes.items():
        norm = np.linalg.norm(w, axis=0)
        keep = norm > 0
        v = w[:, keep] / norm[keep]
        clean = x @ w.T
        rows = []
        for mult in cfg["noise_multipliers"]:
            sigma = mult * cfg["toy_base_mean_code_norm"]
            score = (clean + sigma * noise) @ v
            pred = score > cfg["threshold_fraction"] * norm[keep]
            loss = (pred != presence[:, keep]).sum(axis=1) + presence[:, ~keep].sum(
                axis=1
            )
            rows.append(
                {
                    "multiplier": mult,
                    "sigma": sigma,
                    "risk": float(loss.mean()),
                    "monte_carlo_se": float(loss.std(ddof=1) / np.sqrt(count)),
                }
            )
        out[key] = rows
    return out


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def run(cfg, checkpoint=None):
    p = cfg["pentagon_presence"]
    n = cfg["pentagon_features"]
    cfg["pentagon_hidden"]
    angles = 2 * np.pi * np.arange(n) / n
    rng = np.random.default_rng(cfg["perturbation_seed"])
    offsets = (
        rng.uniform(
            -cfg["angle_perturbation_degrees"], cfg["angle_perturbation_degrees"], n
        )
        * np.pi
        / 180
    )
    a = np.sqrt(cfg["pentagon_energy"] / n)
    base = a * np.vstack([np.cos(angles + offsets), np.sin(angles + offsets)])
    regular = a * np.vstack([np.cos(angles), np.sin(angles)])
    codes, drop = variants(base, regular, cfg)
    states = np.array(list(itertools.product([0, 1], repeat=n)))
    probs = p ** states.sum(1) * (1 - p) ** (n - states.sum(1))
    mean_norm = float(probs @ np.linalg.norm(states @ base.T, axis=1))
    result = {
        "settings": cfg,
        "pentagon": {
            "presence": p,
            "angle_offsets_degrees": (offsets * 180 / np.pi).tolist(),
            "base_mean_code_norm": mean_norm,
            "drop_column_one_based": drop + 1,
            "cases": {},
        },
        "toy": {
            "status": "waiting_for_required_checkpoint_sharing",
            "required_sha256": cfg["toy_checkpoint_sha256"],
        },
    }
    for key, w in codes.items():
        r = readouts(w, cfg)
        r["weights"] = w.tolist()
        reference_stored = (np.linalg.norm(base, axis=0) >= cfg["stored_norm"]) & (
            np.linalg.norm(w, axis=0) > 0
        )
        r["cosine_mean_over_base_stored_retained"] = (
            float(
                np.mean(
                    [
                        r["worst_case_cosines"][i]
                        for i in np.flatnonzero(reference_stored)
                    ]
                )
            )
            if reference_stored.any()
            else None
        )
        r["errors"] = [
            {
                "multiplier": mult,
                "sigma": mult * mean_norm,
                "risk": exact_binary_risk(w, states, probs, mult * mean_norm, cfg),
            }
            for mult in cfg["noise_multipliers"]
        ]
        result["pentagon"]["cases"][key] = r
    if checkpoint:
        path = Path(checkpoint)
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != cfg["toy_checkpoint_sha256"]:
            raise ValueError("Required B1 checkpoint hash does not match")
        z = np.load(path, allow_pickle=False)
        if "w" not in z.files:
            raise ValueError(f"Checkpoint keys need explicit mapping: {z.files}")
        w = np.asarray(z["w"], dtype=float)
        if w.shape != (20, 100):
            raise ValueError(f"Unexpected required toy shape {w.shape}")
        rot, fit = rotate_toy(w, cfg)
        tcodes, drop = variants(w, rot, cfg)
        errors = sampled_risks(tcodes, cfg)
        result["toy"] = {
            "status": "computed_from_verified_checkpoint",
            "checkpoint_sha256": digest,
            "drop_column_one_based": drop + 1,
            "rotation": fit,
            "cases": {},
        }
        for key, code in tcodes.items():
            result["toy"]["cases"][key] = readouts(code, cfg) | {
                "weights": code.tolist(),
                "errors": errors[key],
            }
            reference_stored = (np.linalg.norm(w, axis=0) >= cfg["stored_norm"]) & (
                np.linalg.norm(code, axis=0) > 0
            )
            r = result["toy"]["cases"][key]
            r["cosine_mean_over_base_stored_retained"] = (
                float(
                    np.mean(
                        [
                            r["worst_case_cosines"][i]
                            for i in np.flatnonzero(reference_stored)
                        ]
                    )
                )
                if reference_stored.any()
                else None
            )
    # General counterexample to the quoted universal normalized-drop claim.
    example = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.6]])
    dropped = example.copy()
    dropped[:, 2] = 0
    result["drop_counterexample"] = {
        "base_weights": example.tolist(),
        "drop_column_one_based": 3,
        "base": readouts(example, cfg),
        "drop": readouts(dropped, cfg),
        "interpretation": "Dropping the weakest stored orthogonal column leaves raw interference unchanged and increases fixed-energy interference; the proposal table is not a universal identity.",
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "week2_a1")
    args = ap.parse_args()
    cfg = load()["exact"]["week2_a1"]
    result = run(cfg, args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    result["source_hashes"] = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), ROOT / "config.toml", HERE / "PROTOCOL.md"]
    }
    (args.out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for base in ["pentagon", "toy"]:
        if "cases" not in result[base]:
            continue
        rows = []
        features = []
        for key, r in result[base]["cases"].items():
            row = {
                k: r[k]
                for k in [
                    "energy",
                    "fpd",
                    "squared_dot_interference",
                    "fixed_energy_interference",
                    "stored_count",
                    "cosine_mean_over_nonzero_columns",
                    "cosine_mean_over_currently_stored",
                    "cosine_mean_over_base_stored_retained",
                ]
            }
            row = {"change": key} | row
            for error in r["errors"]:
                row["risk_at_noise_" + str(error["multiplier"])] = error["risk"]
            rows.append(row)
            for i, (norm, cos) in enumerate(
                zip(r["column_norms"], r["worst_case_cosines"], strict=True)
            ):
                features.append(
                    {"change": key, "concept": i + 1, "column_norm": norm, "M_i": cos}
                )
        write_csv(args.out / (base + "_table.csv"), rows)
        write_csv(args.out / (base + "_features.csv"), features)
    summary = json.loads(json.dumps(result))
    for base in ["pentagon", "toy"]:
        for case in summary[base].get("cases", {}).values():
            case.pop("weights", None)
    summary["drop_counterexample"].pop("base_weights", None)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: result[key].get("status", "computed") for key in ["pentagon", "toy"]}
        )
    )


if __name__ == "__main__":
    main()
