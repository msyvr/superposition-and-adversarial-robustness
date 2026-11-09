"""scripts/toy/week3_b7/penalty_grid.py: its safeguards, and a quick run after B5 and B6 end to end."""

import dataclasses
import importlib.util
import json

import pytest

from iuha.config import ROOT, load
from iuha.toy.grid import train_missing
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import grid_jobs


def script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


b6 = script("tune_penalty", ROOT / "scripts" / "toy" / "week3_b6" / "tune_penalty.py")
b7 = script("penalty_grid", ROOT / "scripts" / "toy" / "week3_b7" / "penalty_grid.py")
QUICK = ["--steps", "5", "--restarts", "2", "--grid-points", "2", "--workers", "2"]


def test_the_committed_run_writes_to_the_real_paths():
    args = b7.parse_args([])
    assert (args.checkpoints, args.tuning, args.out, args.quick) == (b7.CHECKPOINTS, b7.TUNING, b7.RESULTS, False)


def test_a_quick_check_must_name_its_own_paths(tmp_path):
    with pytest.raises(SystemExit):
        b7.parse_args(["--steps", "5", "--checkpoints", str(tmp_path)])


@pytest.fixture
def after_b6(tmp_path):
    settings = dataclasses.replace(ToySettings.from_config(load()["toy"]), steps=5, restarts=2, grid_points=2)
    checkpoints, tuning = tmp_path / "ck", tmp_path / "tuning.json"
    train_missing(grid_jobs("adversarial", settings), settings, checkpoints, workers=2)
    b6.main([*QUICK, "--checkpoints", str(checkpoints), "--states", str(tmp_path / "st"), "--out", str(tuning)])
    return checkpoints, tuning


def test_a_quick_run_trains_the_penalty_arm_and_applies_inclusion(after_b6, tmp_path):
    checkpoints, tuning = after_b6
    out = tmp_path / "inclusion.json"
    assert b7.main([*QUICK, "--checkpoints", str(checkpoints), "--tuning", str(tuning), "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    tuned = json.loads(tuning.read_text())
    assert [r["coefficient"] for r in result["by_sparsity"]] == tuned["coefficients"]
    assert sorted(result["kept"] + [e["index"] for e in result["excluded"]]) == [0, 1]
    for r in result["by_sparsity"]:
        assert set(r["penalty_by_restart"]) == {"1", "2"}
        assert set(r["penalty_by_restart"]["1"]) == {"fpd", "weights_sha256"}  # FPD only
        assert r["kept"] == (abs(r["gap"]) <= 0.05)
    assert len(list((checkpoints / "penalty").glob("*.npz"))) == 4


def test_inclusion_refuses_adversarial_models_other_than_b6s_targets(after_b6, tmp_path):
    checkpoints, tuning = after_b6
    tuned = json.loads(tuning.read_text())
    tuned["by_sparsity"][0]["target"]["adversarial_by_restart"]["1"]["weights_sha256"] = "0" * 64
    tuning.write_text(json.dumps(tuned))
    with pytest.raises(SystemExit, match="differ from B6"):
        b7.main([*QUICK, "--checkpoints", str(checkpoints), "--tuning", str(tuning), "--out", str(tmp_path / "i.json")])
