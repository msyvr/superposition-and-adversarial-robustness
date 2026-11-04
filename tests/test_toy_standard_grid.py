"""The summaries and safeguards of scripts/toy/week2_b1/standard_grid.py, whose committed results depend on them."""

import csv
import hashlib
import importlib.util
import math

import pytest

from iuha.config import ROOT

SCRIPT = ROOT / "scripts" / "toy" / "week2_b1" / "standard_grid.py"
spec = importlib.util.spec_from_file_location("standard_grid", SCRIPT)
grid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grid)


def row(sparsity_index, restart, value):
    """A model's row with every summarized readout set to value."""
    return {
        "sparsity_index": sparsity_index,
        "sparsity": sparsity_index / 10,
        "restart": restart,
        **{name: value for name in grid.SUMMARIZED},
        "code_unit_std": [value, 2 * value],
    }


def test_the_committed_run_writes_to_the_real_paths():
    args = grid.parse_args([])
    assert args.checkpoints == ROOT / "checkpoints" / "toy"
    assert args.out == grid.RESULTS


@pytest.mark.parametrize("override", [["--steps", "50"], ["--restarts", "1"]])
def test_a_quick_check_must_name_its_own_paths(override, tmp_path):
    with pytest.raises(SystemExit):
        grid.parse_args(override)
    with pytest.raises(SystemExit):
        grid.parse_args([*override, "--checkpoints", str(tmp_path)])
    args = grid.parse_args([*override, "--checkpoints", str(tmp_path), "--out", str(tmp_path / "q.json")])
    assert args.checkpoints == tmp_path


def test_mean_and_sd_over_restarts():
    assert grid.mean_and_sd([1.0, 2.0, 3.0]) == (2.0, 1.0)
    mean, sd = grid.mean_and_sd([5.0])
    assert mean == 5.0 and math.isnan(sd)


def test_a_nan_restart_makes_the_summary_nan():
    assert all(math.isnan(v) for v in grid.mean_and_sd([1.0, math.nan, 3.0]))


def test_by_sparsity_summarizes_each_sparsity_over_its_restarts():
    summary = grid.by_sparsity([row(1, 1, 2.0), row(0, 1, 1.0), row(1, 2, 4.0), row(0, 2, 3.0)])
    assert [s["sparsity_index"] for s in summary] == [0, 1]
    assert summary[1]["restarts"] == 2
    assert summary[1]["fpd_mean"] == 3.0 and math.isclose(summary[1]["fpd_sd"], math.sqrt(2))
    assert summary[0]["code_mean_norm_mean"] == 2.0


def test_json_safe_writes_nan_as_null_at_any_depth():
    assert grid.json_safe({"a": math.nan, "b": [1.0, math.nan], "c": {"d": math.nan}, "e": "x"}) == {
        "a": None,
        "b": [1.0, None],
        "c": {"d": None},
        "e": "x",
    }


def test_csv_holds_each_unit_in_its_own_column(tmp_path):
    path = tmp_path / "rows.csv"
    grid.write_csv([row(0, 1, 1.5), row(0, 2, 2.5)], path)
    with open(path, newline="") as f:
        read = list(csv.DictReader(f))
    assert len(read) == 2
    assert "code_unit_std" not in read[0]
    assert (float(read[1]["code_unit_std_00"]), float(read[1]["code_unit_std_01"])) == (2.5, 5.0)
    assert float(read[0]["fpd"]) == 1.5


def test_file_sha256_is_the_files_digest(tmp_path):
    path = tmp_path / "w.npz"
    path.write_bytes(b"weights")
    assert grid.file_sha256(path) == hashlib.sha256(b"weights").hexdigest()
