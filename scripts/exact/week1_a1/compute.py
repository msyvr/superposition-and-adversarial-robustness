"""A1: fixed-code radii; run from the team root with uv run python <this file>."""

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from iuha.config import ROOT, load

HERE = Path(__file__).resolve().parent


def dictionaries(n, m, convention, cfg, energy, stored):
    """Use the notes' antipodal pair or regular pentagon, with no training."""
    if (n, m) == (2, 1):
        directions = np.array([[1.0, -1.0]])
    elif (n, m) == (5, 2):
        angles = 2 * math.pi * np.arange(n) / n
        directions = np.vstack([np.cos(angles), np.sin(angles)])
    else:
        raise ValueError("A1 covers only the assigned pair and pentagon")
    if convention == "equal_amplitude":
        shared_a = mono_a = cfg["equal_amplitude"]
    else:
        shared_a = math.sqrt(energy / n)
        mono_a = math.sqrt(energy / m)
    mono = np.zeros((m, n))
    mono[:, stored] = mono_a * np.eye(m)
    return {"sharing": shared_a * directions, "omission": mono}


def row_for(W, state, i, convention, model, cfg):
    n = W.shape[1]
    active = bool(state[i])
    norm = float(np.linalg.norm(W[:, i]))
    row = {
        "convention": convention,
        "model": model,
        "concept": i + 1,
        "state": "".join(str(int(x)) for x in state),
        "label": int(active),
        "encoder_energy": float(np.sum(W * W)),
        "column_norm": norm,
    }
    if norm == 0:
        row.update(
            detector="constant_absent",
            threshold=None,
            tied_threshold=None,
            score=0.0,
            signed_margin=None,
            prediction=0,
            correct=not active,
            M=None,
            concept_radius=0.0 if active else "inf",
            code_radius=0.0 if active else "inf",
        )
        return row
    v = W[:, i] / norm
    threshold = norm * cfg["midpoint_fraction"]
    beta = W.T @ v
    score = float(v @ W @ state)
    margin_unsigned = score - threshold
    # Pentagon cosines belong to Q(sqrt(5)); exact ties have both
    # rational coefficients zero. Avoid using floating-point sign at ties.
    exact_tie = False
    if n == 5 and model == "sharing":
        adjacent = int(state[(i - 1) % n] + state[(i + 1) % n])
        distant = int(state[(i - 2) % n] + state[(i + 2) % n])
        rational4 = int(4 * state[i] - adjacent - distant - 2)
        radical4 = adjacent - distant
        exact_tie = rational4 == 0 and radical4 == 0
        if exact_tie:
            margin_unsigned = 0.0
            score = threshold
    signed_margin = (2 * int(active) - 1) * margin_unsigned
    prediction = int(margin_unsigned > 0)
    correct = prediction == int(active)
    G = W.T @ W
    M = float(G[i, i] / np.linalg.norm(G[i]))
    row.update(
        detector="matched_midpoint",
        threshold=threshold,
        tied_threshold=norm * threshold,
        score=score,
        signed_margin=signed_margin,
        prediction=prediction,
        correct=correct,
        M=M,
        exact_tie=exact_tie,
        concept_radius=max(0.0, signed_margin) / float(np.linalg.norm(beta)),
        code_radius=max(0.0, signed_margin),
    )
    return row


def save_csv(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (HERE / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    cfg = load()["track_a"]["a1"]
    tol = cfg["numerical_tolerance"]
    output = {"settings": cfg, "pair": [], "pentagon": [], "all_pentagon_states": []}
    saved_codes = []
    # Pair first; refuse the pentagon if any of its assigned checks fails.
    for n, m, energy, stored in zip(
        cfg["concept_counts"],
        cfg["hidden_widths"],
        cfg["equal_total_energies"],
        cfg["omission_stored_indices"],
        strict=True,
    ):
        rows = []
        for convention in ("equal_amplitude", "equal_energy"):
            codes = dictionaries(n, m, convention, cfg, energy, stored)
            for model, W in codes.items():
                saved_codes.append(
                    {
                        "n": n,
                        "m": m,
                        "convention": convention,
                        "model": model,
                        "W": W.tolist(),
                    }
                )
                for i in range(n):
                    for state in (np.zeros(n), np.eye(n)[i]):
                        row = row_for(W, state, i, convention, model, cfg)
                        rows.append(row)
                        if n == 2 and i == 0:
                            want_x = 0.5 / math.sqrt(2) if model == "sharing" else 0.5
                            want_h = (
                                0.5 / math.sqrt(2)
                                if model == "sharing" and convention == "equal_energy"
                                else 0.5
                            )
                            assert abs(row["concept_radius"] - want_x) < tol
                            assert abs(row["code_radius"] - want_h) < tol
                if n == 5:
                    for bits in itertools.product((0, 1), repeat=n):
                        for i in range(n):
                            output["all_pentagon_states"].append(
                                row_for(W, np.array(bits), i, convention, model, cfg)
                            )
        output["pair" if n == 2 else "pentagon"] = rows
    output["dictionaries"] = saved_codes
    output["source_hashes"] = {
        str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in (HERE / "compute.py", HERE / "PROTOCOL.md", ROOT / "config.toml")
    }
    output["status"] = "pair_checks_passed_pentagon_computed"
    (HERE / "radii.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    save_csv("pair_radii.csv", output["pair"])
    save_csv("pentagon_radii.csv", output["pentagon"])
    save_csv("pentagon_all_states.csv", output["all_pentagon_states"])
    summary = []
    for convention in ("equal_amplitude", "equal_energy"):
        for model in ("sharing", "omission"):
            r = next(
                r
                for r in output["pentagon"]
                if r["convention"] == convention
                and r["model"] == model
                and r["concept"] == 1
                and r["label"] == 1
            )
            summary.append(
                {
                    k: r[k]
                    for k in (
                        "convention",
                        "model",
                        "M",
                        "concept_radius",
                        "code_radius",
                    )
                }
            )
    print(
        json.dumps(
            {"status": output["status"], "pentagon_isolated_present": summary}, indent=2
        )
    )


if __name__ == "__main__":
    main()
