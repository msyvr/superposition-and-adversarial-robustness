"""Pure NumPy/SciPy tests; no Torch install or SAE fitting is needed."""

import hashlib
import importlib.util
import json

import numpy as np
import pytest

from iuha.config import ROOT


def api():
    path = ROOT / "scripts/exact/week2_p3_count_diagnostic/diagnostic.py"
    spec = importlib.util.spec_from_file_location("count_diagnostic_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_entropy_is_not_number_of_alive_atoms():
    module = api()
    balanced = np.ones(40)
    unbalanced = balanced.copy()
    unbalanced[0] = 40
    assert module.effective_count(balanced)[0] == pytest.approx(40)
    assert module.effective_count(unbalanced)[0] < 20
    assert np.count_nonzero(unbalanced) == 40


def test_gaussian_relu_moments_include_mean_bias_and_degenerate_variance():
    module = api()
    observed = module.positive_normal_mean(
        np.array([0.0, 2.0, -2.0]), np.array([1.0, 0.0, 0.0])
    )
    assert observed == pytest.approx([1 / np.sqrt(2 * np.pi), 2.0, 0.0])
    positive, negative = module.positive_normal_mean(np.array([1.0, -1.0]), np.ones(2))
    assert positive - negative == pytest.approx(1.0)


def test_exact_uniform_mask_moments_distinguish_mean_from_covariance():
    module = api()
    w = np.array([[1.0, 1.0], [1.0, -1.0]])
    mean, covariance = module.input_moments(w, 0.5)
    assert mean == pytest.approx([0.5, 0])
    assert covariance == pytest.approx((0.5 / 3 - 0.5**2 / 4) * (w @ w.T))


def test_centered_signed_orthobasis_reference_has_count_2m():
    module = api()
    a = np.vstack([np.eye(20), -np.eye(20), np.zeros((160, 20))])
    counts = module.gaussian_counts(np.zeros(20), np.eye(20), a, np.zeros(200), 200)
    assert counts["aligned_ideal_count"] == pytest.approx(40, rel=1e-6)
    assert counts["actual_dictionary_count"] == pytest.approx(
        counts["aligned_ideal_count"]
    )


def test_checkpoint_hash_and_metadata_guards(tmp_path):
    module = api()
    path = tmp_path / "case.npz"
    job = {"arm": "standard", "sparsity_index": 7, "sparsity": 0.4, "restart": 6}
    np.savez(path, w=np.zeros((20, 100)), job=json.dumps(job))
    case = {"index": 7, "sparsity": 0.4, "restart": 6, "sha256": "wrong"}
    with pytest.raises(ValueError, match="SHA256"):
        module.load_checkpoint(path, case)
    case["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert module.load_checkpoint(path, case).shape == (20, 100)
    case["restart"] = 1
    with pytest.raises(ValueError, match="metadata"):
        module.load_checkpoint(path, case)


def test_summary_check_does_not_accept_inconsistent_entropy():
    module = api()
    summary = {
        "cases": [{"fits": [{"count": 3.0, "entropy": 0.0, "heldout_fvu": 0.001}]}]
    }
    with pytest.raises(ValueError, match="entropy"):
        module.summary_check(summary)


def test_fresh_fit_record_has_retained_replay_schema(tmp_path):
    module = api()
    case = {"sha256": "checkpoint"}
    cfg = {"source_sha256": "source"}
    fits = [{"seed": 1001, "count": 40.0, "heldout_fvu": 0.001,
             "stored_source_columns": 98}]
    module.write_case_record(tmp_path, case, fits, cfg)
    saved = json.loads((tmp_path / "diagnostic.json").read_text())
    assert saved["checkpoint_sha256"] == "checkpoint"
    assert saved["count_source_sha256"] == "source"
    assert saved["original_model"]["stored_count"] == 98
    assert saved["fits"][0]["original_fit"] is None
    assert saved["fits"][0]["count"] == 40.0
