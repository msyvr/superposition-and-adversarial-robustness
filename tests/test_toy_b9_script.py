"""scripts/toy/week3_b9/outcomes.py on constructed readouts whose outcome is known."""

import importlib.util
import json

import pytest

from iuha.config import ROOT
from iuha.decision import SCALE_ARTIFACT
from iuha.toy.grid import file_sha256

spec = importlib.util.spec_from_file_location("b9_outcomes", ROOT / "scripts" / "toy" / "week3_b9" / "outcomes.py")
b9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b9)

NOISE = [0.0, 0.01, -0.01, 0.02, -0.02, 0.005, -0.005, 0.015, -0.015, 0.0]
# per arm: FPD falls under adversarial training; the penalty arm, at its FPD, is as robust (a scale artifact)
VALUES = {"standard": {"fpd": 5.0, "vulnerability": 1.3, "count_raw": 30.0},
          "adversarial": {"fpd": 4.0, "vulnerability": 1.1, "count_raw": 25.0},
          "penalty": {"fpd": 4.0, "vulnerability": 1.1, "count_raw": 26.0}}


def model(arm, k, r, noise):
    v = VALUES[arm]
    return {"arm": arm, "sparsity_index": k, "sparsity": k / 10, "restart": r, "fpd": v["fpd"] + noise,
            "interference": v["fpd"] / 10 + noise, "vulnerability": v["vulnerability"] + noise,
            "attacked_over_clean": v["vulnerability"] + noise, "fixed_energy_interference": 0.5 + noise,
            "stored_count": 90.0 + noise, "worst_case_cosine_stored_mean": None if k == 0 else 0.9,
            "code_mean_norm": 5.0 + noise, "count_raw": v["count_raw"] + noise, "count_rescale": 28.0 + noise,
            "count_standardize": 40.0 + noise}


@pytest.fixture
def inputs(tmp_path):
    inclusion = tmp_path / "inclusion.json"
    inclusion.write_text(json.dumps({"kept": [0, 1, 2], "excluded": [{"index": 3, "sparsity": 0.3, "gap": 0.07}]}))
    (tmp_path / "p4.json").write_text(json.dumps({"superposition_range": {"indices": [1, 2, 3]}}))
    for arm in VALUES:
        models = [model(arm, k, r, n) for k in range(4) for r, n in enumerate(NOISE, start=1)]
        (tmp_path / f"readouts_{arm}.json").write_text(json.dumps({
            "models": models, "inclusion_sha256": file_sha256(inclusion) if arm == "penalty" else None}))
    return ["--readouts", str(tmp_path), "--inclusion", str(inclusion), "--p4", str(tmp_path / "p4.json"),
            "--out-dir", str(tmp_path)]


def test_the_outcomes_on_constructed_readouts(inputs, tmp_path):
    assert b9.main(inputs) == 0
    fpd = json.loads((tmp_path / "outcome_fpd.json").read_text())
    assert fpd["result"]["outcome"] == SCALE_ARTIFACT
    assert fpd["kept_sparsity_indices"] == [1, 2] and fpd["excluded_by_inclusion"] == [3]
    assert fpd["per_restart"]["fpd"]["adversarial"] == pytest.approx([4.0 + n for n in NOISE])
    count = json.loads((tmp_path / "outcome_count.json").read_text())
    assert count["result"]["count_adv_minus_std"]["raw"]["estimate"] == pytest.approx(-5.0)
    assert set(json.loads((tmp_path / "outcome_interference.json").read_text())["per_restart"]) == {
        "interference", "vulnerability", "fixed_energy_interference", "stored_count"}
    assert sorted(p.stem for p in (tmp_path / "figures").glob("*.png")) == sorted(b9.PLOTTED)


def test_the_penalty_readouts_must_follow_this_inclusion_file(inputs, tmp_path):
    (tmp_path / "inclusion.json").write_text(json.dumps({"kept": [0, 1, 2, 3], "excluded": []}))
    with pytest.raises(SystemExit, match="another inclusion file"):
        b9.main(inputs)
