"""Independent small-case checks of Week-3 preparation, no arm comparisons."""

import importlib.util
import json

import numpy as np
import pytest

from iuha.config import ROOT, load


def module(name, folder, monkeypatch):
    path = ROOT / "scripts/exact" / folder
    monkeypatch.syspath_prepend(str(path))
    spec = importlib.util.spec_from_file_location("test_" + name, path / (name + ".py"))
    item = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(item)
    return item


def test_orthogonal_and_signed_pair_cosines(monkeypatch):
    api = module("readout", "week3_a2", monkeypatch)
    assert api.geometry(np.eye(2), 0.5)["cosine_per_feature"] == [1, 1]
    assert api.geometry(np.array([[1.0, -1.0]]), 0.5)[
        "cosine_per_feature"
    ] == pytest.approx([2**-0.5] * 2)


def test_omitted_and_weak_columns_are_not_conflated(monkeypatch):
    api = module("readout", "week3_a2", monkeypatch)
    g = api.geometry(np.array([[1.0, 0.2, 0]]), 0.5)
    assert g["stored_count"] == 1
    assert g["cosine_per_feature"][0] == pytest.approx(1 / np.sqrt(1.04))
    assert g["cosine_per_feature"][2] is None
    assert g["mean_cosine_over_stored"] == g["cosine_per_feature"][0]


def test_energy_matching_and_cosine_scale_invariance(monkeypatch):
    api = module("readout", "week3_a2", monkeypatch)
    w = np.array([[1.0, -0.2], [0.7, 1.0]])
    matched, factor = api.energy_match(w, 17)
    assert np.sum(matched * matched) == pytest.approx(17)
    assert np.allclose(matched, w * factor)
    assert api.geometry(w, 0.5)["cosine_per_feature"] == pytest.approx(
        api.geometry(matched, 0.5)["cosine_per_feature"]
    )
    with pytest.raises(ValueError):
        api.energy_match(np.zeros((2, 2)), 17)


def test_detector_omission_cost_and_midpoint_tie(monkeypatch):
    api = module("readout", "week3_a2", monkeypatch)
    w = np.array([[1.0, 0.0]])
    present = np.array([[False, False], [True, False], [True, True], [False, True]])
    h = np.array([[0.0], [0.49], [0.5], [0.0]])
    error, per_feature = api.mismatch_counts(h, present, w, np.zeros_like(h), 0, 0.5)
    assert error.tolist() == [0, 1, 1, 1]
    assert per_feature.tolist() == [1, 2]


@pytest.mark.parametrize("w", [[], [[float("nan")]], [[float("inf")]]])
def test_invalid_weights_rejected(w, monkeypatch):
    api = module("readout", "week3_a2", monkeypatch)
    with pytest.raises(ValueError):
        api.checked_weights(w)


def test_no_stored_features_is_explicit(monkeypatch):
    api = module("readout", "week3_a2", monkeypatch)
    g = api.geometry(np.zeros((2, 3)), 0.5)
    assert g["mean_cosine_over_stored"] is None
    assert g["cosine_per_feature"] == [None] * 3


def test_missing_freeze_blocks_before_inputs_are_opened(tmp_path, monkeypatch):
    api = module("run", "week3_a2", monkeypatch)
    absent = tmp_path / "missing"
    with pytest.raises(ValueError, match="freeze"):
        api.run_arm(absent, absent, absent, absent, None, absent, {})
    assert not absent.exists()


def test_unfinished_main_cannot_be_used_as_freeze(monkeypatch):
    api = module("run", "week3_a2", monkeypatch)
    # This pinned historical document is known to contain owner placeholders.
    with pytest.raises(ValueError, match="placeholders"):
        api.freeze_gate("ff6500f40361d9129c4eb673252eacf18b659687")


def test_checkpoint_hash_and_metadata(tmp_path, monkeypatch):
    api = module("run", "week3_a2", monkeypatch)
    path = tmp_path / "example.npz"
    job = {"arm": "standard", "sparsity_index": 0, "sparsity": 0.0, "restart": 1}
    np.savez(path, w=np.eye(2), job=json.dumps(job))
    row = job | {"weights_sha256": api.digest(path), "fpd": 1.0}
    assert api.checkpoint(path, row, {"n_hidden": 2, "n_features": 2}).shape == (2, 2)
    row["weights_sha256"] = "wrong"
    with pytest.raises(ValueError, match="hash"):
        api.checkpoint(path, row, {"n_hidden": 2, "n_features": 2})


def test_collector_rejects_missing_duplicate_and_nonfinite_rows(monkeypatch):
    api = module("prepare", "week3_a1", monkeypatch)
    plan = {
        "jobs": [{"case": "p", "measure": "effective_count", "sae_seed": 1}],
        "cases": [],
    }
    row = {"case": "p", "measure": "effective_count", "sae_seed": 1, "value": 2.0}
    with pytest.raises(ValueError, match="Missing"):
        api.collect(plan, [])
    with pytest.raises(ValueError, match="duplicated"):
        api.collect(plan, [row, row])
    with pytest.raises(ValueError, match="finite"):
        api.collect(plan, [row | {"value": float("nan")}])


def test_stochastic_controls_against_known_answers(monkeypatch):
    api = module("run", "week3_a2", monkeypatch)
    report = api.validate(load()["exact"]["week3_a2"])
    assert report["status"] == "implementation_validation_passed"
    assert all(c["pass"] for c in report["checks"])


def test_full_runner_on_synthetic_manifest_and_saved_checkpoint(tmp_path, monkeypatch):
    api = module("run", "week3_a2", monkeypatch)
    monkeypatch.setattr(
        api, "freeze_gate", lambda _: {"commit": "synthetic-unit-test-only"}
    )
    w = np.array([[1.0, -0.7]])
    job = {"arm": "standard", "sparsity_index": 0, "sparsity": 0.8, "restart": 1}
    path = tmp_path / "s00_r01.npz"
    np.savez(path, w=w, job=json.dumps(job))
    row = job | {
        "weights_sha256": api.digest(path),
        "fpd": float(np.sum(w * w)),
        "code_mean_norm": 0.2,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"settings": {"grid_points": 1, "restarts": 1}, "models": [row]})
    )
    inclusion = tmp_path / "included.json"
    inclusion.write_text(
        json.dumps(
            {
                "kept_sparsity_indices": [0],
                "excluded_sparsity_indices": [],
                "fixed_before_other_readouts": True,
                "evidence": "synthetic fixture",
            }
        )
    )
    cfg = load()["exact"]["week3_a2"] | {
        "n_features": 2,
        "n_hidden": 1,
        "samples": 100,
        "batch_size": 17,
    }
    out = tmp_path / "result.json"
    result = api.run_arm(manifest, manifest, tmp_path, inclusion, "test", out, cfg)
    saved = json.loads(out.read_text())
    assert result["models"] == 1
    assert saved["models"][0]["target_standard_mean_energy"] == pytest.approx(1.49)
    assert len(saved["models"][0]["risks"]) == 4
    assert saved["models"][0]["geometry_original_weights"]["stored_count"] == 2
    with pytest.raises(ValueError, match="overwritten"):
        api.run_arm(manifest, manifest, tmp_path, inclusion, "test", out, cfg)


def test_geometry_matches_independent_column_inner_products(monkeypatch):
    api = module("readout", "week3_a2", monkeypatch)
    w = np.array([[1.0, -0.7, 0.2], [0.3, 0.1, 1.0]])
    observed = api.geometry(w, 0.5)["cosine_per_feature"]
    expected = []
    for i in range(w.shape[1]):
        numerator = sum(float(x * x) for x in w[:, i])
        overlaps = [
            sum(float(a * b) for a, b in zip(w[:, i], w[:, j], strict=True))
            for j in range(w.shape[1])
        ]
        expected.append(numerator / sum(x * x for x in overlaps) ** 0.5)
    assert observed == pytest.approx(expected)


def test_figure_rejects_job_plans_in_place_of_measurements(monkeypatch):
    api = module("figure", "week3_a1", monkeypatch)
    with pytest.raises(ValueError, match="actual collected"):
        api.entries({}, {"status": "inputs_only"}, {})


def test_collect_preserves_seed_identity_and_order(monkeypatch):
    api = module("prepare", "week3_a1", monkeypatch)
    plan = {
        "jobs": [
            {"case": "p", "measure": measure, "sae_seed": seed}
            for measure in ["effective_count", "normalized_topk_error"]
            for seed in [1, 2]
        ],
        "cases": [{"case": "p"}],
    }
    rows = [dict(j, value=float(j["sae_seed"])) for j in reversed(plan["jobs"])]
    collected = api.collect(plan, rows)
    assert all(r["seed_ids"] == [1, 2] for r in collected)
    assert all(r["seed_values"] == [1.0, 2.0] for r in collected)


def test_figure_comparison_table_keeps_all_changes_and_seed_differences(monkeypatch):
    api = module("figure", "week3_a1", monkeypatch)
    cfg = load()["exact"]["week3_a1"]
    source = {
        base: {
            "cases": {
                change: {m: 1.0 for m in api.MEASURES[:3]}
                for change in ["base", *cfg["changes"]]
            }
        }
        for base in ["pentagon", "toy"]
    }
    rows = [
        {
            "case": f"{base}_{change}",
            "measure": measure,
            "seed_ids": cfg["sae_seeds"],
            "seed_values": [1.0 if change == "base" else 2.0] * 5,
            "mean": 1.0 if change == "base" else 2.0,
        }
        for base in ["pentagon", "toy"]
        for change in ["base", *cfg["changes"]]
        for measure in api.MEASURES[3:]
    ]
    table = api.entries(
        source, {"status": "collected_actual_measurements", "results": rows}, cfg
    )
    assert len(table) == 30
    assert all(
        r["same_seed_differences"] == [1.0] * 5
        for r in table
        if r["measure"] in api.MEASURES[3:]
    )
    assert all(
        r["prediction"] == "depends on dropped feature"
        for r in table
        if r["change"] == "drop" and r["measure"] == "fixed_energy_interference"
    )
