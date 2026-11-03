"""Week 3 A2 entry point: validate on synthetic cases or run after the freeze."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import readout
from scipy.special import ndtr

from iuha.config import ROOT, load

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_gate(commit, reference="origin/main"):
    """Require an actual main-branch ancestor with no outstanding owner placeholders."""
    if not commit:
        raise ValueError("A committed main-branch preregistration freeze is required")
    sha = subprocess.check_output(
        ["git", "rev-parse", f"{commit}^{{commit}}"], cwd=ROOT, text=True
    ).strip()
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, reference],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    document = subprocess.check_output(
        ["git", "show", f"{sha}:docs/prereg.md"], cwd=ROOT, text=True, encoding="utf-8"
    )
    if any(
        "TO FILL" in line and line.startswith(("- **TO FILL", "|"))
        for line in document.splitlines()
    ):
        raise ValueError("The supplied preregistration still has owner placeholders")
    return {
        "commit": sha,
        "prereg_sha256": hashlib.sha256(document.encode()).hexdigest(),
        "limitation": "Operator must supply the agreed freeze commit; absence of placeholders alone is not mentor approval.",
    }


def validate(cfg):
    v = cfg["validation"]
    args = {
        "samples": v["samples"],
        "batch_size": v["batch_size"],
        "seed": v["seed"],
        "threshold_fraction": cfg["threshold_fraction"],
    }
    p, sigma = v["presence"], v["absolute_sigma"]
    checks = []
    # Symmetry around the midpoint makes a present uniform amplitude wrong half
    # the time. The absent false-positive probability is the normal tail.
    for name, w, expected in [
        ("one_orthogonal_feature", np.eye(1), (1 - p) * ndtr(-0.5 / sigma) + p / 2),
        (
            "one_stored_one_omitted",
            np.array([[1.0, 0.0]]),
            (1 - p) * ndtr(-0.5 / sigma) + p / 2 + p,
        ),
    ]:
        row = readout.simulate(w, 1 - p, [sigma], **args)[0]
        tolerance = (
            v["z_tolerance"] * row["monte_carlo_standard_error"]
            + v["absolute_tolerance"]
        )
        passed = abs(row["expected_errors_per_example"] - expected) <= tolerance
        checks.append(
            {
                "case": name,
                "expected": float(expected),
                "observed": row["expected_errors_per_example"],
                "mc_standard_error": row["monte_carlo_standard_error"],
                "tolerance": float(tolerance),
                "pass": bool(passed),
            }
        )
    w = np.array([[1.0, -0.7, 0.2], [0.0, 0.3, 1.0]])
    first = readout.simulate(w, 1 - p, [0, sigma], **args)
    second = readout.simulate(w * 3, 1 - p, [0, sigma * 3], **args)
    assert first[0]["errors_per_feature"] == second[0]["errors_per_feature"]
    assert first[1]["errors_per_feature"] == second[1]["errors_per_feature"]
    small_batch = dict(args, batch_size=137)
    assert readout.simulate(w, 1 - p, [0, sigma], **small_batch) == first
    checks += [
        {"case": "scale_covariance_of_detection", "pass": True},
        {"case": "batch_size_independent_random_streams", "pass": True},
    ]
    if not all(c["pass"] for c in checks):
        raise AssertionError(checks)
    return {
        "status": "implementation_validation_passed",
        "research_outcome": "none; synthetic controls only",
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__},
        "source_sha256": {
            "run.py": digest(Path(__file__)),
            "readout.py": digest(HERE / "readout.py"),
            "config.toml": digest(ROOT / "config.toml"),
        },
        "settings": v,
        "checks": checks,
    }


def checkpoint(path, row, cfg):
    if digest(path) != row["weights_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    with np.load(path, allow_pickle=False) as archive:
        w = readout.checked_weights(archive["w"])
        job = json.loads(str(archive["job"]))
    for name in ["arm", "sparsity_index", "sparsity", "restart"]:
        if job[name] != row[name]:
            raise ValueError(f"Checkpoint metadata mismatch: {name}")
    if w.shape != (cfg["n_hidden"], cfg["n_features"]):
        raise ValueError("Checkpoint dimensions differ from configured task")
    if abs(np.sum(w * w) / w.shape[0] - row["fpd"]) > 1e-5:
        raise ValueError("Manifest FPD does not agree with checkpoint")
    return w


def run_arm(manifest, standard, checkpoint_dir, inclusion, freeze, out, cfg):
    proof = freeze_gate(
        freeze
    )  # Before looking at any arm weights or producing a readout.
    source = json.loads(manifest.read_text(encoding="utf-8"))
    baseline = json.loads(standard.read_text(encoding="utf-8"))
    selection = json.loads(inclusion.read_text(encoding="utf-8"))
    models = source["models"]
    arms = {r["arm"] for r in models}
    if len(arms) != 1 or next(iter(arms)) not in cfg["allowed_arms"]:
        raise ValueError("Manifest must contain exactly one configured arm")
    arm = next(iter(arms))
    std = baseline["models"]
    if any(r["arm"] != "standard" for r in std):
        raise ValueError("Energy reference must be the standard arm")
    indices = set(range(baseline["settings"]["grid_points"]))
    restarts = set(range(1, baseline["settings"]["restarts"] + 1))
    expected = {(i, r) for i in indices for r in restarts}
    for records in [models, std]:
        keys = [(r["sparsity_index"], r["restart"]) for r in records]
        if len(keys) != len(set(keys)) or set(keys) != expected:
            raise ValueError(
                "Expected a complete grid manifest with unique sparsity/restart keys"
            )
    kept, excluded = map(
        set,
        [selection["kept_sparsity_indices"], selection["excluded_sparsity_indices"]],
    )
    if (
        kept & excluded
        or kept | excluded != indices
        or not selection["fixed_before_other_readouts"]
    ):
        raise ValueError(
            "Inclusion decision must partition the grid and precede readouts"
        )
    if not selection.get("evidence"):
        raise ValueError("Inclusion decision needs its recorded evidence/commit")
    if out.exists():
        raise ValueError(
            "Choose a new output path; original results will not be overwritten"
        )
    target = {
        i: float(
            np.mean(
                [r["fpd"] * cfg["n_hidden"] for r in std if r["sparsity_index"] == i]
            )
        )
        for i in kept
    }
    records = []
    for row in sorted(models, key=lambda r: (r["sparsity_index"], r["restart"])):
        i, restart = row["sparsity_index"], row["restart"]
        if i not in kept:
            continue
        s = next(r["sparsity"] for r in std if r["sparsity_index"] == i)
        if row["sparsity"] != s:
            raise ValueError("Arm and reference sparsities differ")
        path = checkpoint_dir / f"s{i:02d}_r{restart:02d}.npz"
        w = checkpoint(path, row, cfg)
        geometric = readout.geometry(w, cfg["stored_norm"])
        matched, factor = readout.energy_match(w, target[i])
        mean_norm = float(row["code_mean_norm"]) * factor
        if not np.isfinite(mean_norm) or mean_norm <= 0:
            raise ValueError("Expected positive saved mean code norm")
        rows = readout.simulate(
            matched,
            s,
            np.array(cfg["noise_multipliers"]) * mean_norm,
            samples=cfg["samples"],
            batch_size=cfg["batch_size"],
            seed=[cfg["seed"], i, restart],
            threshold_fraction=cfg["threshold_fraction"],
        )
        for multiplier, risk in zip(cfg["noise_multipliers"], rows, strict=True):
            risk["noise_multiplier"] = multiplier
            risk.pop(
                "errors_per_feature"
            )  # Per-feature cosine is retained; compact risks are model-level.
        records.append(
            {
                "sparsity_index": i,
                "sparsity": s,
                "restart": restart,
                "weights_sha256": row["weights_sha256"],
                "geometry_original_weights": geometric,
                "target_standard_mean_energy": target[i],
                "weight_multiplier": factor,
                "matched_mean_code_norm": mean_norm,
                "risks": rows,
            }
        )
    report = {
        "status": "completed_registered_readouts",
        "arm": arm,
        "freeze": proof,
        "settings": cfg,
        "manifest_sha256": digest(manifest),
        "reference_sha256": digest(standard),
        "inclusion_sha256": digest(inclusion),
        "inclusion_evidence": selection["evidence"],
        "models": records,
        "excluded_sparsities": sorted(excluded),
        "interpretation": "MC standard errors concern input/noise integration, not inference across trained models.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return {"arm": arm, "models": len(records), "out": str(out)}


def main():
    cfg = load()["exact"]["week3_a2"]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("validate")
    check.add_argument(
        "--out", type=Path, default=ROOT / "results/week3_a2_validation.json"
    )
    run = sub.add_parser("run")
    for name in ["manifest", "standard-manifest", "checkpoint-dir", "inclusion", "out"]:
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--freeze-commit", required=True)
    args = parser.parse_args()
    if args.command == "validate":
        report = validate(cfg)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    else:
        print(
            json.dumps(
                run_arm(
                    args.manifest,
                    args.standard_manifest,
                    args.checkpoint_dir,
                    args.inclusion,
                    args.freeze_commit,
                    args.out,
                    cfg,
                )
            )
        )


if __name__ == "__main__":
    main()
