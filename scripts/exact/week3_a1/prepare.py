"""Export existing A1 constructed-code inputs and the pending measurement jobs.

This prepares inputs and a result schema. It does not fit either SAE or invent
measurement values. Supply results.json from the existing Week-2 A1 run.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from iuha.config import ROOT, load

BASES = ("pentagon", "toy")


def prepare(source, out, cfg):
    if out.exists():
        raise ValueError(
            "Choose a new directory; existing inputs will not be overwritten"
        )
    data = json.loads(source.read_text(encoding="utf-8"))
    if (
        data["settings"]["pentagon_presence"] != 0.2
        or data["settings"]["toy_sparsity"] != 0.9
    ):
        raise ValueError("Not the existing approved constructed-case settings")
    jobs, cases, cautions = [], [], []
    prepared = []
    for base_index, base in enumerate(BASES):
        source_cases = data[base]["cases"]
        if set(source_cases) != {"base", *cfg["changes"]}:
            raise ValueError("Expected the base and the three original changes")
        first = np.asarray(source_cases["base"]["weights"], float)
        expected_shape = (2, 5) if base == "pentagon" else (20, 100)
        if first.shape != expected_shape:
            raise ValueError("Source constructed-code shape mismatch")
        rng = np.random.default_rng([cfg["input_seed"], base_index])
        n = first.shape[1]
        p = (
            data["settings"]["pentagon_presence"]
            if base == "pentagon"
            else 1 - data["settings"]["toy_sparsity"]
        )
        presence = rng.random((cfg["input_rows"], n)) < p
        inputs = (
            presence.astype(float)
            if base == "pentagon"
            else presence * rng.random(presence.shape)
        )
        for change, row in source_cases.items():
            w = np.asarray(row["weights"], dtype=float)
            if w.shape != expected_shape or not np.isfinite(w).all():
                raise ValueError("Invalid constructed weights")
            if abs(np.sum(w * w) - row["energy"]) > 1e-10:
                raise ValueError("Source weights disagree with saved energy")
            m, n = w.shape
            key = f"{base}_{change}"
            atoms, topk_atoms = (
                cfg["count_atoms_per_concept"] * n,
                cfg["topk_expansion"] * m,
            )
            if cfg["topk_k"] > topk_atoms:
                raise ValueError("TopK k exceeds its dictionary size")
            if cfg["topk_k"] == topk_atoms:
                cautions.append(
                    f"{key}: k equals all {topk_atoms} TopK atoms; no latent truncation. Retain the specified setting and ask mentor to confirm interpretation before fitting."
                )
            prepared.append((key, (inputs @ w.T)[:, :, None]))
            cases.append(
                {
                    "case": key,
                    "base": base,
                    "change": change,
                    "shape": [m, n],
                    "presence": p,
                    "input_law": "Bernoulli binary"
                    if base == "pentagon"
                    else "Bernoulli times independent Uniform[0,1]",
                    "weights_float64_sha256": hashlib.sha256(
                        w.astype("<f8").tobytes()
                    ).hexdigest(),
                    "energy": row["energy"],
                    "count_atoms": atoms,
                    "topk_atoms": topk_atoms,
                    "topk_k": cfg["topk_k"],
                }
            )
            for measure in ["effective_count", "normalized_topk_error"]:
                for seed in cfg["sae_seeds"]:
                    jobs.append(
                        {
                            "case": key,
                            "measure": measure,
                            "sae_seed": seed,
                            "input_file": key + ".npz",
                            "dictionary_atoms": atoms
                            if measure == "effective_count"
                            else topk_atoms,
                            "k": cfg["topk_k"]
                            if measure == "normalized_topk_error"
                            else None,
                        }
                    )
    report = {
        "status": "inputs_and_job_plan_only; no SAE measurements",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "settings": cfg,
        "cases": cases,
        "jobs": jobs,
        "cautions": cautions,
        "results_schema": {
            "case": "one case key",
            "measure": "effective_count or normalized_topk_error",
            "sae_seed": "one configured seed",
            "value": "actual measured finite nonnegative number",
        },
        "dependencies": "Shared count/TopK implementations and mentor-reviewed seeds/settings; no P5 runs performed.",
    }
    out.mkdir(parents=True)
    for key, h in prepared:
        np.savez_compressed(out / (key + ".npz"), hidden_activations=h)
    (out / "jobs.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def collect(plan, rows):
    expected = {(j["case"], j["measure"], j["sae_seed"]) for j in plan["jobs"]}
    keys = [(r["case"], r["measure"], r["sae_seed"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Missing, duplicated or unexpected measured rows")
    if any(not np.isfinite(r["value"]) or r["value"] < 0 for r in rows):
        raise ValueError("Expected finite nonnegative actual measurements")
    results = []
    for case in plan["cases"]:
        for measure in ["effective_count", "normalized_topk_error"]:
            selected = sorted(
                (
                    r
                    for r in rows
                    if r["case"] == case["case"] and r["measure"] == measure
                ),
                key=lambda r: r["sae_seed"],
            )
            values = [r["value"] for r in selected]
            results.append(
                {
                    "case": case["case"],
                    "measure": measure,
                    "seed_values": values,
                    "seed_ids": [r["sae_seed"] for r in selected],
                    "mean": float(np.mean(values)),
                    "sample_sd": float(np.std(values, ddof=1)),
                    "interpretation": "SAE seed spread on a fixed code, not independent trained-model replication",
                }
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("prepare")
    create.add_argument("--a1-results", type=Path, required=True)
    create.add_argument("--out", type=Path, default=ROOT / "results/week3_a1_inputs")
    results = sub.add_parser("collect")
    results.add_argument("--plan", type=Path, required=True)
    results.add_argument("--measurements", type=Path, required=True)
    results.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        report = prepare(args.a1_results, args.out, load()["exact"]["week3_a1"])
        print(
            json.dumps(
                {
                    "cases": len(report["cases"]),
                    "pending_fits": len(report["jobs"]),
                    "cautions": report["cautions"],
                },
                indent=2,
            )
        )
    else:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        rows = json.loads(args.measurements.read_text(encoding="utf-8"))
        report = {
            "status": "collected_actual_measurements",
            "results": collect(plan, rows),
        }
        if args.out.exists():
            raise ValueError(
                "Choose a new output file; existing results are not overwritten"
            )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(json.dumps({"case_measure_summaries": len(report["results"])}))


if __name__ == "__main__":
    main()
