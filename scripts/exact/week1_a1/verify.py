"""Independent A1 replay, including minimum-norm constrained boundary solves."""

import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
from provenance import source_hashes
from scipy.optimize import minimize

from iuha.config import load

HERE = Path(__file__).resolve().parent


def main():
    data = json.loads((HERE / "radii.json").read_text(encoding="utf-8"))
    tolerance = data["settings"]["numerical_tolerance"]
    settings = load()["track_a"]["a1"]
    assert data["settings"] == settings, "A1 settings differ from the saved result"
    assert data["source_hashes"] == source_hashes(settings), "A1 source fingerprint mismatch"
    lookup = {
        (d["n"], d["convention"], d["model"]): np.array(d["W"])
        for d in data["dictionaries"]
    }
    errors = []
    solver_errors = []
    boundary_errors = []
    checked = 0
    for group, n in (("pair", 2), ("pentagon", 5), ("all_pentagon_states", 5)):
        for row in data[group]:
            W = lookup[n, row["convention"], row["model"]]
            i = row["concept"] - 1
            state = np.array(list(map(int, row["state"])), dtype=float)
            w = W[:, i]
            length = float(np.sqrt(sum(float(x) ** 2 for x in w)))
            if not length:
                expected = 0.0 if state[i] else "inf"
                assert row["concept_radius"] == row["code_radius"] == expected
                assert row["M"] is None
                continue
            # Work with the tied score, unlike compute.py's unit score.
            G = W.T @ W
            theta = length**2 / 2
            score = float(
                sum(float(x) * float(y) for x, y in zip(G[i], state, strict=True))
            )
            signed = (2 * state[i] - 1) * (score - theta)
            if n == 5 and row["model"] == "sharing":
                adjacent = state[(i - 1) % n] + state[(i + 1) % n]
                distant = state[(i - 2) % n] + state[(i + 2) % n]
                with localcontext() as ctx:
                    ctx.prec = 60
                    algebraic = (
                        Decimal(int(4 * state[i] - adjacent - distant - 2))
                        + Decimal(int(adjacent - distant)) * Decimal(5).sqrt()
                    ) / 4
                exact_tie = algebraic == 0
                assert row["exact_tie"] == exact_tie
                if exact_tie:
                    signed = 0.0
                else:
                    assert (algebraic > 0) == (score - theta > 0)
                expected_prediction = int(algebraic > 0)
            else:
                expected_prediction = int(score > theta)
            assert row["prediction"] == expected_prediction
            assert row["correct"] == (expected_prediction == state[i])
            beta_norm = math.sqrt(sum(float(x) ** 2 for x in G[i]))
            wanted = (max(0.0, signed) / beta_norm, max(0.0, signed) / length)
            errors.extend(
                [
                    abs(row["concept_radius"] - wanted[0]),
                    abs(row["code_radius"] - wanted[1]),
                ]
            )
            errors.append(abs(row["M"] - G[i, i] / beta_norm))
            checked += 1
            if group == "all_pentagon_states":
                continue
            # Independent optimization: min ||d||^2/2 subject to reaching
            # the decision boundary. Start at zero; do not supply the formula.
            for normal in (G[i], w):
                offset = score - theta
                result = minimize(
                    lambda d: float(d @ d / 2),
                    np.zeros(len(normal)),
                    jac=lambda d: d,
                    method="SLSQP",
                    constraints=[
                        {
                            "type": "eq",
                            "fun": lambda d, a=normal, c=offset: float(a @ d + c),
                            "jac": lambda d, a=normal: a,
                        }
                    ],
                    options={"ftol": 1e-14, "maxiter": 100},
                )
                assert result.success, result.message
                expected = (
                    row["concept_radius"] if len(normal) == n else row["code_radius"]
                )
                solver_errors.append(abs(float(np.linalg.norm(result.x)) - expected))
                boundary_errors.append(abs(float(normal @ result.x + offset)))
                # A slightly smaller norm keeps the originally correct sign;
                # a slightly larger displacement changes it.
                label_sign = 2 * state[i] - 1
                assert label_sign * float(normal @ (0.99 * result.x) + offset) > 0
                assert label_sign * float(normal @ (1.01 * result.x) + offset) < 0
    for (n, convention, model), W in lookup.items():
        if convention == "equal_energy":
            assert abs(float(np.sum(W * W)) - W.shape[0]) < tolerance
        if model == "sharing":
            for i in range(n):
                G = W.T @ W
                assert (
                    abs(G[i, i] / np.linalg.norm(G[i]) - math.sqrt(W.shape[0] / n))
                    < tolerance
                )
    assert max(errors) < tolerance
    assert max(solver_errors) < tolerance
    assert max(boundary_errors) < tolerance
    ties = {
        convention: sum(
            r.get("exact_tie", False)
            for r in data["all_pentagon_states"]
            if r["model"] == "sharing" and r["convention"] == convention
        )
        for convention in ("equal_amplitude", "equal_energy")
    }
    assert set(ties.values()) == {20}
    report = {
        "status": "verified",
        "finite_readout_rows_replayed": checked,
        "independent_boundary_optimization_count": len(solver_errors),
        "max_radius_or_alignment_error": max(errors),
        "max_solver_radius_error": max(solver_errors),
        "max_boundary_residual": max(boundary_errors),
        "exact_pentagon_threshold_ties": ties,
        "limitations": "Fixed codes and midpoint detectors; unrestricted L2 attacks; no learned or pixel-space certificate. Constant-absent errors are not robust successes.",
    }
    (HERE / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
