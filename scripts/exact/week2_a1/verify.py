"""Independent scalar replay of Gram readouts and exact state-conditioned risks."""

import argparse
import itertools
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np

from iuha.config import ROOT, load

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "week2_a1")
    args = ap.parse_args()
    r = json.loads((args.out / "results.json").read_text())
    cfg = load()["exact"]["week2_a1"]
    errors = []
    assert cfg == r["settings"]
    for name, digest in r["source_hashes"].items():
        assert (
            sha256(
                ((ROOT / name) if name == "config.toml" else (HERE / name)).read_bytes()
            ).hexdigest()
            == digest
        ), name
    p = cfg["pentagon_presence"]
    n = cfg["pentagon_features"]
    m = cfg["pentagon_hidden"]
    base = np.array(r["pentagon"]["cases"]["base"]["weights"])
    mean_norm = 0.0
    for bits in itertools.product((0, 1), repeat=n):
        probability = math.prod(p if x else 1 - p for x in bits)
        h = [sum(base[a, j] * bits[j] for j in range(n)) for a in range(m)]
        mean_norm += probability * math.sqrt(sum(x * x for x in h))
    errors.append(abs(mean_norm - r["pentagon"]["base_mean_code_norm"]))
    count = 0
    for case in r["pentagon"]["cases"].values():
        w = np.array(case["weights"])
        norms = [
            math.sqrt(sum(float(w[a, i]) ** 2 for a in range(m))) for i in range(n)
        ]
        gram = [
            [sum(float(w[a, i]) * float(w[a, j]) for a in range(m)) for j in range(n)]
            for i in range(n)
        ]
        energy = sum(x * x for x in norms)
        raw = sum(gram[i][j] ** 2 for i in range(n) for j in range(n) if i != j) / (
            n * (n - 1)
        )
        errors.extend(
            [
                abs(case["energy"] - energy),
                abs(case["fpd"] - energy / m),
                abs(case["squared_dot_interference"] - raw),
                abs(case["fixed_energy_interference"] - raw / (energy / n) ** 2),
            ]
        )
        for i in range(n):
            if not norms[i]:
                assert case["worst_case_cosines"][i] is None
                continue
            cosine = gram[i][i] / math.sqrt(sum(g * g for g in gram[i]))
            errors.append(abs(cosine - case["worst_case_cosines"][i]))
        for row in case["errors"]:
            sigma = row["multiplier"] * mean_norm
            error = 0.0
            for bits in itertools.product((0, 1), repeat=n):
                probability = math.prod(p if x else 1 - p for x in bits)
                for i in range(n):
                    if not norms[i]:
                        error += probability * bits[i]
                        continue
                    score = sum(gram[i][j] * bits[j] for j in range(n)) / norms[i]
                    margin = (2 * bits[i] - 1) * (
                        score - cfg["threshold_fraction"] * norms[i]
                    )
                    error += (
                        probability * 0.5 * math.erfc(margin / (sigma * math.sqrt(2)))
                    )
            errors.append(abs(error - row["risk"]))
            count += 1
    c = r["pentagon"]["cases"]
    t = cfg["scale_factor"]
    assert abs(c["scale"]["energy"] / c["base"]["energy"] - t * t) < 1e-13
    assert (
        abs(
            c["scale"]["squared_dot_interference"]
            / c["base"]["squared_dot_interference"]
            - t**4
        )
        < 1e-13
    )
    assert (
        abs(
            c["scale"]["fixed_energy_interference"]
            - c["base"]["fixed_energy_interference"]
        )
        < 1e-13
    )
    assert np.allclose(
        c["scale"]["worst_case_cosines"], c["base"]["worst_case_cosines"], atol=1e-13
    )
    assert abs(c["rotation"]["energy"] - c["base"]["energy"]) < 1e-13
    assert np.allclose(
        c["rotation"]["column_norms"], c["base"]["column_norms"], atol=1e-13
    )
    rotation = np.array(c["rotation"]["weights"])
    fp = float(np.sum((rotation @ rotation.T) ** 2))
    lower = c["rotation"]["energy"] ** 2 / m
    assert abs(fp - lower) < 1e-13
    example = r["drop_counterexample"]
    assert (
        example["drop"]["fixed_energy_interference"]
        > example["base"]["fixed_energy_interference"]
    )
    assert (
        example["drop"]["squared_dot_interference"]
        == example["base"]["squared_dot_interference"]
    )
    assert max(errors) < 1e-12
    toy_check = {"status": r["toy"]["status"]}
    if "cases" in r["toy"]:
        cases = r["toy"]["cases"]
        toy_base = np.asarray(cases["base"]["weights"])
        mt, nt = toy_base.shape
        rng = np.random.default_rng(cfg["toy_data_noise_seed"])
        present = rng.random((cfg["toy_sample_count"], nt)) >= cfg["toy_sparsity"]
        data = present * rng.random(present.shape)
        gaussian = rng.standard_normal((len(data), mt))
        metric_differences = []
        risk_differences = []
        se_differences = []
        for case in cases.values():
            w = np.asarray(case["weights"])
            # Separate route: calculate each detector's clean score through
            # data @ Gram rather than through the encoded vectors.
            gram = np.array(
                [
                    [
                        sum(float(w[a, i]) * float(w[a, j]) for a in range(mt))
                        for j in range(nt)
                    ]
                    for i in range(nt)
                ]
            )
            norms = np.sqrt(np.diag(gram))
            keep = norms > 0
            energy = float(np.diag(gram).sum())
            raw = float(
                sum(gram[i, j] ** 2 for i in range(nt) for j in range(nt) if i != j)
                / (nt * (nt - 1))
            )
            metric_differences.extend(
                [
                    abs(energy - case["energy"]),
                    abs(energy / mt - case["fpd"]),
                    abs(raw - case["squared_dot_interference"]),
                    abs(raw / (energy / nt) ** 2 - case["fixed_energy_interference"]),
                ]
            )
            assert (
                int(np.count_nonzero(norms >= cfg["stored_norm"]))
                == case["stored_count"]
            )
            for i in range(nt):
                if not norms[i]:
                    assert case["worst_case_cosines"][i] is None
                else:
                    independent_m = gram[i, i] / math.sqrt(
                        sum(float(x) ** 2 for x in gram[i])
                    )
                    metric_differences.append(
                        abs(independent_m - case["worst_case_cosines"][i])
                    )
            scores = (data @ gram[:, keep]) / norms[keep]
            projected_noise = (gaussian @ w[:, keep]) / norms[keep]
            for row in case["errors"]:
                prediction = (
                    scores + row["sigma"] * projected_noise
                    > cfg["threshold_fraction"] * norms[keep]
                )
                loss = np.count_nonzero(prediction != present[:, keep], axis=1)
                loss += np.count_nonzero(present[:, ~keep], axis=1)
                risk_differences.append(abs(float(loss.mean()) - row["risk"]))
                se_differences.append(
                    abs(
                        float(np.std(loss, ddof=1) / np.sqrt(len(loss)))
                        - row["monte_carlo_se"]
                    )
                )
        assert max(metric_differences) < 1e-11
        assert max(risk_differences) == 0
        assert max(se_differences) == 0
        assert np.allclose(
            cases["rotation"]["column_norms"],
            cases["base"]["column_norms"],
            rtol=0,
            atol=1e-13,
        )
        base_stored = np.linalg.norm(toy_base, axis=0) >= cfg["stored_norm"]
        rotation = np.asarray(cases["rotation"]["weights"])
        assert np.array_equal(rotation[:, ~base_stored], toy_base[:, ~base_stored])
        toy_check = {
            "status": "independently_replayed",
            "risk_entries": len(risk_differences),
            "maximum_metric_difference": max(metric_differences),
            "maximum_risk_difference": max(risk_differences),
            "maximum_standard_error_difference": max(se_differences),
            "sample_count": cfg["toy_sample_count"],
            "method": "scalar Gram and data @ Gram detector replay",
        }
    result = {
        "status": "verified",
        "exact_pentagon_risk_entries": count,
        "max_scalar_replay_difference": max(errors),
        "mean_code_norm": mean_norm,
        "rotation_frame_potential": fp,
        "rotation_universal_lower_bound": lower,
        "rotation_gap": fp - lower,
        "scale_identities_pass": True,
        "drop_counterexample_confirmed": True,
        "trained_checkpoint_status": r["toy"]["status"],
        "trained_verification": toy_check,
        "limits": "No real-network measurement; fixed binary pentagon and trained uniform-amplitude toy use different data laws. Midpoint presence detection is an explicit convention, not the reconstruction objective or a Bayes-optimal rule.",
    }
    (args.out / "verification.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
