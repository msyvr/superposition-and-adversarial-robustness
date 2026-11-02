"""scripts/toy/week3_b8/readouts.py: the penalty arm waits for B7, and a quick run of every arm end to end."""

import dataclasses
import importlib.util
import json

import pytest

from iuha.config import ROOT, load
from iuha.toy.grid import train_missing
from iuha.toy.p3 import P3Settings
from iuha.toy.settings import ToySettings
from iuha.toy.sweep import grid_jobs


def script(name, *parts):
    spec = importlib.util.spec_from_file_location(name, ROOT.joinpath("scripts", "toy", *parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


b6 = script("tune_penalty", "week3_b6", "tune_penalty.py")
b7 = script("penalty_grid", "week3_b7", "penalty_grid.py")
b8 = script("b8_readouts", "week3_b8", "readouts.py")
QUICK = ["--steps", "5", "--restarts", "2", "--grid-points", "2", "--workers", "2"]


def test_the_committed_run_reads_the_real_paths():
    args = b8.parse_args([])
    assert (args.checkpoints, args.states, args.inclusion, args.out_dir) == (b8.CHECKPOINTS, b8.STATES,
                                                                             b8.INCLUSION, b8.OUT_DIR)
    assert args.arms == ["standard", "adversarial", "penalty"] and not args.quick


def test_a_quick_check_must_name_its_own_paths(tmp_path):
    with pytest.raises(SystemExit):
        b8.parse_args(["--max-epochs", "2", "--checkpoints", str(tmp_path), "--states", str(tmp_path)])


@pytest.fixture
def after_b7(tmp_path):
    settings = dataclasses.replace(ToySettings.from_config(load()["toy"]), steps=5, restarts=2, grid_points=2)
    ck = tmp_path / "ck"
    for arm in ("standard", "adversarial"):
        train_missing(grid_jobs(arm, settings), settings, ck, workers=2)
    paths = {"ck": ck, "tuning": tmp_path / "tuning.json", "inclusion": tmp_path / "inclusion.json"}
    b6.main([*QUICK, "--checkpoints", str(ck), "--states", str(tmp_path / "b6"), "--out", str(paths["tuning"])])
    b7.main([*QUICK, "--checkpoints", str(ck), "--tuning", str(paths["tuning"]), "--out", str(paths["inclusion"])])
    return paths


def b8_args(paths, tmp_path, *extra):
    return [*QUICK, "--max-epochs", "2", "--checkpoints", str(paths["ck"]), "--states", str(tmp_path / "b8"),
            "--tuning", str(paths["tuning"]), "--inclusion", str(paths["inclusion"]), "--out-dir", str(tmp_path),
            *extra]


def test_the_penalty_arm_waits_for_b7s_inclusion(after_b7, tmp_path):
    after_b7["inclusion"].unlink()
    with pytest.raises(SystemExit, match="post"):
        b8.main(b8_args(after_b7, tmp_path, "--arms", "penalty"))


def test_a_quick_run_reads_every_arm(after_b7, tmp_path):
    assert b8.main(b8_args(after_b7, tmp_path)) == 0
    for arm in ("standard", "adversarial", "penalty"):
        result = json.loads((tmp_path / f"readouts_{arm}.json").read_text())
        models = result["models"]
        assert len(models) == 4 and {m["arm"] for m in models} == {arm}
        assert all(m["vulnerability"] == 1.0 for m in models if m["sparsity_index"] == 0)
        assert all(len(m["count_fits"]) == 6 and m["count_raw"] > 0 for m in models)
        assert [c["restarts"] for c in result["by_sparsity"]] == [2, 2]
    penalty = json.loads((tmp_path / "readouts_penalty.json").read_text())
    assert penalty["inclusion_sha256"] and all(m["coefficient"] > 0 for m in penalty["models"])


def test_the_code_version_is_read_once_before_any_result_is_written(after_b7, tmp_path, monkeypatch):
    """An arm's results file is untracked, so a code version read after it was written would call the tree dirty."""
    written_at_each_read = []

    def code_version(paths):
        written_at_each_read.append(sorted(p.name for p in tmp_path.glob("readouts_*.json")))
        return {"git_head": "0" * 40, "uncommitted_changes": False}

    monkeypatch.setattr(b8, "code_version", code_version)
    assert b8.main(b8_args(after_b7, tmp_path, "--arms", "standard", "adversarial")) == 0
    assert written_at_each_read == [[]]


def test_the_real_run_attaches_p3s_counts_to_the_models_b1_recorded():
    """On the committed B1 and P3 files: each standard model gets P3's counts, with the count.py version P3 ran and
    the rescale reference P3 used (B1's mean code norm at the sparsity), and a model that is not B1's file is
    refused."""
    settings = ToySettings.from_config(load()["toy"])
    p3 = P3Settings.from_config(load()["toy_p3"])
    digests, norms = b8.standard_record(settings)
    assert len(digests) == 300 and len(norms) == 30
    rows = [{"sparsity_index": k, "restart": r, "weights_sha256": d, "count_version": None, "reference_norm": None}
            for (k, r), d in sorted(digests.items())]
    attached = b8.attach_p3_counts(rows, settings, None, p3, digests, norms)
    p3_results = json.loads(b8.P3_RESULTS.read_text())
    p3_models = {(m["sparsity_index"], m["restart"]): m for m in p3_results["models"]}
    for row in attached:
        assert row["count_raw"] == p3_models[(row["sparsity_index"], row["restart"])]["count_raw"]
        assert len(row["count_fits"]) == 6
        assert row["count_version"] == p3_results["count_py"]["version"] == "count.py 2026-10-24 v1"
        assert row["reference_norm"] == norms[row["sparsity_index"]]
    with pytest.raises(SystemExit, match="not the file B1 recorded"):
        b8.attach_p3_counts([{**rows[0], "weights_sha256": "0" * 64}], settings, None, p3, digests, norms)
