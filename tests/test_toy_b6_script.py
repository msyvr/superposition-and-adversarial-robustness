"""scripts/toy/week3_b6/tune_penalty.py: its safeguards, and a quick run end to end on five-step models."""

import dataclasses
import importlib.util
import json

import pytest

from iuha.config import ROOT, load
from iuha.toy.grid import train_missing
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import grid_jobs

SCRIPT = ROOT / "scripts" / "toy" / "week3_b6" / "tune_penalty.py"
spec = importlib.util.spec_from_file_location("tune_penalty", SCRIPT)
b6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b6)

QUICK = ["--steps", "5", "--restarts", "1", "--grid-points", "2"]


def test_the_committed_run_writes_to_the_real_paths():
    args = b6.parse_args([])
    assert (args.checkpoints, args.states, args.out) == (b6.CHECKPOINTS, b6.STATES, b6.RESULTS)


@pytest.mark.parametrize("override", [["--steps", "5"], ["--restarts", "1"], ["--grid-points", "2"]])
def test_a_quick_check_must_name_its_own_paths(override, tmp_path):
    with pytest.raises(SystemExit):
        b6.parse_args([*override, "--checkpoints", str(tmp_path), "--out", str(tmp_path / "q.json")])


def quick_settings():
    settings = ToySettings.from_config(load()["toy"])
    return dataclasses.replace(settings, steps=5, restarts=1, grid_points=2)


def test_tuning_waits_for_every_adversarial_model(tmp_path):
    with pytest.raises(SystemExit, match="not saved yet"):
        b6.main([*QUICK, "--checkpoints", str(tmp_path), "--states", str(tmp_path / "s"),
                 "--out", str(tmp_path / "q.json")])


def test_a_quick_run_tunes_every_sparsity_and_records_every_model(tmp_path):
    checkpoints, states, out = tmp_path / "ck", tmp_path / "states", tmp_path / "tuning.json"
    train_missing(grid_jobs("adversarial", quick_settings()), quick_settings(), checkpoints, workers=2)
    paths = ["--checkpoints", str(checkpoints), "--states", str(states), "--out", str(out)]
    assert b6.main([*QUICK, "--workers", "2", *paths]) == 0
    results = json.loads(out.read_text())
    assert [r["sparsity_index"] for r in results["by_sparsity"]] == [0, 1]
    assert results["coefficients"] == [r["coefficient"] for r in results["by_sparsity"]]
    assert all(set(step["fpd_by_seed"]) == {"101", "102", "103"} for r in results["by_sparsity"] for step in r["steps"])
    assert results["tuning_models"] == len(list(states.glob("*.json")))
    # a second run reads every model back from its file and gives the same results
    first = results["by_sparsity"]
    assert b6.main([*QUICK, "--workers", "2", *paths]) == 0
    assert json.loads(out.read_text())["by_sparsity"] == first
