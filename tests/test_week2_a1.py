"""Check the identities and actual counterexample used in constructed A1."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

from iuha.config import ROOT, load


def module():
    spec = importlib.util.spec_from_file_location(
        "week2_a1", ROOT / "scripts/exact/week2_a1/run.py"
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_scale_invariance_and_detector_rescaling():
    api = module()
    cfg = load()["exact"]["week2_a1"]
    w = np.array([[1.0, -0.8], [0.1, 0.4]])
    a, b = api.readouts(w, cfg), api.readouts(0.5 * w, cfg)
    assert b["fpd"] == pytest.approx(a["fpd"] / 4)
    assert b["squared_dot_interference"] == pytest.approx(
        a["squared_dot_interference"] / 16
    )
    assert b["fixed_energy_interference"] == pytest.approx(
        a["fixed_energy_interference"]
    )
    assert b["worst_case_cosines"] == pytest.approx(a["worst_case_cosines"])
    states = np.array(list(itertools.product([0, 1], repeat=2)))
    probs = np.array([0.64, 0.16, 0.16, 0.04])
    assert api.exact_binary_risk(0.5 * w, states, probs, 0.1, cfg) == pytest.approx(
        api.exact_binary_risk(w, states, probs, 0.2, cfg)
    )


def test_drop_counterexample_retains_missing_target_loss():
    api = module()
    cfg = load()["exact"]["week2_a1"]
    w = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.6]])
    assert api.weakest_stored(w, cfg) == 2
    before = api.readouts(w, cfg)
    w[:, 2] = 0
    after = api.readouts(w, cfg)
    assert after["squared_dot_interference"] == before["squared_dot_interference"]
    assert after["fixed_energy_interference"] / before[
        "fixed_energy_interference"
    ] == pytest.approx(1.3924)
    assert after["worst_case_cosines"][2] is None
    states = np.array(list(itertools.product([0, 1], repeat=3)))
    probs = np.full(8, 1 / 8)
    assert api.exact_binary_risk(w, states, probs, 0.01, cfg) >= 0.5


def test_regular_pentagon_reaches_frame_bound():
    api = module()
    cfg = load()["exact"]["week2_a1"]
    theta = np.arange(5) * 2 * np.pi / 5
    w = np.sqrt(0.4) * np.array([np.cos(theta), np.sin(theta)])
    assert w @ w.T == pytest.approx(np.eye(2))
    row = api.readouts(w, cfg)
    assert row["squared_dot_interference"] == pytest.approx(0.06)
    assert row["fixed_energy_interference"] == pytest.approx(0.375)


def test_one_feature_gaussian_detection_formula():
    from scipy.special import ndtr

    api = module()
    cfg = load()["exact"]["week2_a1"]
    w = np.array([[1.0, 0.0]])
    states = np.array([[0, 0], [1, 0]])
    probs = np.array([0.8, 0.2])
    assert api.exact_binary_risk(w, states, probs, 0.3, cfg) == pytest.approx(
        ndtr(-0.5 / 0.3)
    )


def test_checkpoint_hash_guard(tmp_path: Path):
    api = module()
    cfg = load()["exact"]["week2_a1"]
    bad = tmp_path / "wrong.npz"
    bad.write_bytes(b"not the required checkpoint")
    with pytest.raises(ValueError, match="hash does not match"):
        api.run(cfg, bad)
