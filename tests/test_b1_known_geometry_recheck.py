"""scripts/exact/week9_b1/b1_known_geometry_recheck.py: the second check of the known-geometry numbers (week 9 B1)."""

import copy
import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from iuha.config import ROOT


def load(name: str, *parts: str):
    spec = importlib.util.spec_from_file_location(name, ROOT.joinpath("scripts", *parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kg = load("b1_known_geometry_recheck", "exact", "week9_b1", "b1_known_geometry_recheck.py")
COMMITTED = ROOT / "scripts" / "exact" / "week9_b1" / "b1_known_geometry_recheck.json"
CHECKPOINT = os.environ.get("IUHA_TOY_CHECKPOINT")
# A rerun on another platform can differ from the committed report in the last bits of a recomputed float (the Gram
# matrix goes through BLAS, the risk through erfc). Everything that is not a recomputed float must be identical.
REPLAY_TOLERANCE = {"rel": 1e-9, "abs": 1e-12}


def same_up_to_replay(a, b) -> bool:
    """True if two JSON values are equal, allowing floats to differ within the replay tolerance."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_up_to_replay(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_up_to_replay(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and isinstance(b, float):
        return a == pytest.approx(b, **REPLAY_TOLERANCE)
    return type(a) is type(b) and a == b


def assert_same_checks(committed: list, mine: list, replayed: tuple = ("recomputed", "abs_diff")) -> None:
    """The same checks in the same order: names, committed inputs, limits and pass flags exactly, and the recomputed
    values within the replay tolerance."""
    assert [(c["group"], c["name"]) for c in committed] == [(c["group"], c["name"]) for c in mine]
    for theirs, ours in zip(committed, mine, strict=True):
        exact = [k for k in theirs if k not in replayed]
        assert {k: theirs[k] for k in exact} == {k: ours[k] for k in exact}, theirs["name"]
        assert same_up_to_replay({k: theirs[k] for k in theirs if k in replayed},
                                 {k: ours[k] for k in ours if k in replayed}), theirs["name"]


COUNTEREXAMPLE = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.6]])  # week 2 A1's README: columns (1,0), (1,0), (0,.6)


def regular_pentagon(energy: float = 2.0) -> np.ndarray:
    angles = 2 * np.pi * np.arange(5) / 5
    return math.sqrt(energy / 5) * np.vstack([np.cos(angles), np.sin(angles)])


def test_readouts_on_the_readme_counterexample():
    out = kg.readouts(COUNTEREXAMPLE)
    assert out["energy"] == pytest.approx(2.36)
    assert out["fpd"] == pytest.approx(1.18)
    assert out["squared_dot_interference"] == pytest.approx(2 / 6)
    assert out["fixed_energy_interference"] == pytest.approx(1875 / 3481)
    assert out["stored_count"] == 3


def test_dropping_the_weakest_column_can_raise_fixed_energy_interference():
    assert kg.weakest_stored(COUNTEREXAMPLE) == 2
    dropped = kg.dropped(COUNTEREXAMPLE, 2)
    assert kg.readouts(dropped)["fixed_energy_interference"] == pytest.approx(0.75)
    assert COUNTEREXAMPLE[1, 2] == 0.6  # the input is not changed in place


def test_weakest_stored_takes_the_first_of_tied_columns_and_ignores_unstored_ones():
    w = np.array([[0.1, 0.9, 0.7, 0.7], [0.0, 0.0, 0.0, 0.0]])
    assert kg.weakest_stored(w) == 2


def test_mean_m_uses_the_base_stored_columns_that_remain():
    w = regular_pentagon()
    stored = np.linalg.norm(w, axis=0) >= kg.STORED_NORM
    full = kg.readouts(w, stored)["mean_m_base_stored"]
    assert full == pytest.approx(math.sqrt(0.4))  # a tight frame: M_i = ||w_i|| sqrt(m / E)
    shrunk = kg.readouts(0.5 * w, stored)  # no column is stored any more, and the mean still covers the base's five
    assert shrunk["stored_count"] == 0
    assert shrunk["mean_m_base_stored"] == pytest.approx(full)
    assert math.isnan(kg.readouts(0.5 * w, np.zeros(5, bool))["mean_m_base_stored"])
    after = kg.readouts(kg.dropped(w, 0), stored)
    assert after["stored_count"] == 4
    assert not math.isnan(after["mean_m_base_stored"])


def test_tight_frame_readouts_equal_the_direct_ones_on_a_regular_pentagon():
    w = regular_pentagon()
    direct, analytic = kg.readouts(w, np.ones(5, bool)), kg.tight_frame_readouts(w)
    for name in ("energy", "fpd", "squared_dot_interference", "fixed_energy_interference"):
        assert analytic[name] == pytest.approx(direct[name], rel=1e-12)
    assert analytic["m"] == pytest.approx([math.sqrt(0.4)] * 5)
    assert analytic["frame_potential_bound"] == pytest.approx(2.0)


def test_exact_risk_of_one_feature_is_one_gaussian_tail():
    w = np.array([[0.8], [0.0]])
    expected = 0.5 * math.erfc(0.4 / 0.3 / math.sqrt(2))  # at the midpoint a miss and a false alarm are equally likely
    assert kg.exact_risk(w, 0.3, 0.2) == pytest.approx(expected, rel=1e-12)


def test_exact_risk_weights_misses_by_presence_and_false_alarms_by_absence():
    def tail(z):
        return 0.5 * math.erfc(z / math.sqrt(2))

    w = np.array([[0.8], [0.0]])  # threshold 0.3 x 0.8 = 0.24: a miss needs noise below -0.56, a false alarm above 0.24
    expected = 0.2 * tail(0.56 / 0.3) + 0.8 * tail(0.24 / 0.3)
    assert kg.exact_risk(w, 0.3, 0.2, threshold=0.3) == pytest.approx(expected, rel=1e-12)


def test_exact_risk_obeys_the_scale_identity_and_keeps_a_dropped_target():
    w = kg.pentagon_codes(kg.settings())["base"]
    assert kg.exact_risk(0.5 * w, 0.1, 0.2) == pytest.approx(kg.exact_risk(w, 0.2, 0.2), rel=1e-12)
    # The dropped concept is always called absent, so it adds its presence probability to the other four's errors
    # (it still enters their inputs, so compare at a noise where that leaves the others' errors unchanged in kind).
    with_target = kg.exact_risk(kg.dropped(w, 0), 0.2, 0.2)
    others_only = with_target - 0.2
    assert others_only > 0
    assert kg.exact_risk(np.zeros((2, 3)), 0.2, 0.2) == pytest.approx(3 * 0.2)  # every target dropped: all missed


def test_figure_rows_pair_the_seeds_of_base_and_changed_fits():
    records = [{"case": f"toy_{case}", "measure": "effective_count", "sae_seed": seed, "value": value}
               for case, values in (("base", (1.0, 3.0)), ("drop", (0.5, 2.0))) for seed, value in zip((1001, 1002), values)]
    rows = kg.figure_rows(records)
    row = rows[("toy", "drop", "effective_count")]
    assert row["base_value"] == pytest.approx(2.0)
    assert row["changed_value"] == pytest.approx(1.25)
    assert row["change_minus_base"] == pytest.approx(-0.75)
    assert row["same_seed_differences"] == pytest.approx([-0.5, -1.0])


def test_figure_rows_refuse_unpaired_seeds():
    records = [{"case": "toy_base", "measure": "effective_count", "sae_seed": 1001, "value": 1.0},
               {"case": "toy_drop", "measure": "effective_count", "sae_seed": 1002, "value": 1.0}]
    with pytest.raises(ValueError, match="seeds"):
        kg.figure_rows(records)


@pytest.fixture(scope="module")
def inputs():
    return kg.load_inputs()


@pytest.fixture(scope="module")
def report(inputs):
    return kg.recheck(inputs)


def test_every_check_passes_without_the_checkpoint(report):
    assert [c["name"] for c in report["checks"] if not c["ok"]] == []
    assert report["ok"] is True
    assert report["toy_checkpoint"] is None
    groups = {c["group"] for c in report["checks"]}
    assert {"pentagon readouts", "pentagon risk", "pentagon features", "risk scale identity", "figure 1 fits",
            "figure 1 exact rows", "fit facts"} <= groups
    assert not any(g.startswith("toy") for g in groups)


def test_the_pentagon_recheck_covers_every_table_cell(report):
    assert sum(c["group"] == "pentagon readouts" for c in report["checks"]) == 4 * 8
    assert sum(c["group"] == "pentagon risk" for c in report["checks"]) == 4 * 4 + 1
    assert report["pentagon"]["drop_column_one_based"] == 1


def test_a_changed_table_value_is_caught(inputs):
    changed = copy.deepcopy(inputs)
    changed["pentagon_table"] = changed["pentagon_table"].replace("0.3490474406536985", "0.3490484406536985", 1)
    report = kg.recheck(changed)
    assert [c["group"] for c in report["checks"] if not c["ok"]] == ["pentagon readouts"]


def test_a_nan_in_a_committed_per_feature_file_is_caught(inputs):
    changed = copy.deepcopy(inputs)
    rows = changed["pentagon_features"].splitlines()
    rows[3] = ",".join([*rows[3].split(",")[:2], "nan", rows[3].split(",")[3]])  # the third concept's norm
    changed["pentagon_features"] = "\n".join(rows) + "\n"
    report = kg.recheck(changed)
    assert [c["group"] for c in report["checks"] if not c["ok"]] == ["pentagon features"]


def test_largest_difference_keeps_a_nan_anywhere_in_the_list():
    assert kg.largest_difference([1.0, 2.0], [1.0, 2.5]) == pytest.approx(0.5)
    assert math.isnan(kg.largest_difference([1.0, 2.0, 3.0], [1.0, math.nan, 3.0]))
    assert kg.check("g", "n", [1.0, 2.0], [1.0, math.nan])["ok"] is False
    assert kg.check("g", "n", [1.0, 2.0], [1.0])["ok"] is False


def test_a_changed_fit_record_is_caught(inputs):
    changed = copy.deepcopy(inputs)
    record = next(r for r in changed["fit_records"] if r["case"] == "toy_drop" and r["measure"] == "effective_count")
    record["value"] += 0.01
    report = kg.recheck(changed)
    assert any(not c["ok"] and c["group"] == "figure 1 fits" for c in report["checks"])


def test_committed_report_equals_a_rerun_outside_the_toy_checks(report):
    committed = json.loads(COMMITTED.read_text(encoding="utf-8"))
    mine = json.loads(json.dumps(report))
    keep = [c for c in committed["checks"] if not c["group"].startswith("toy")]
    assert_same_checks(keep, mine["checks"])
    assert same_up_to_replay(committed["pentagon"], mine["pentagon"])
    assert committed["toy_checkpoint"] is not None  # the committed report was run with the checkpoint


@pytest.mark.skipif(not CHECKPOINT or not Path(CHECKPOINT).is_file(), reason="set IUHA_TOY_CHECKPOINT to s29_r01.npz")
def test_every_check_passes_with_the_checkpoint():
    report = kg.recheck(kg.load_inputs(Path(CHECKPOINT)))
    assert [c["name"] for c in report["checks"] if not c["ok"]] == []
    groups = {c["group"] for c in report["checks"]}
    assert {"toy readouts", "toy features", "toy noise level", "toy risk (the registered draws)",
            "toy risk (independent Monte Carlo)"} <= groups
    replayed = [c for c in report["checks"] if c["group"] == "toy risk (the registered draws)"]
    assert len(replayed) == 12 and all(c["abs_diff"] < 1e-9 for c in replayed)
    assert report["toy"]["drop_column_one_based"] == 83
    committed = json.loads(COMMITTED.read_text(encoding="utf-8"))
    mine = json.loads(json.dumps(report))
    sampled = ("toy risk (independent Monte Carlo)", "toy noise level")  # their limits come from the draws
    for group in dict.fromkeys(c["group"] for c in mine["checks"]):
        theirs, ours = ([c for c in r["checks"] if c["group"] == group] for r in (committed, mine))
        assert_same_checks(theirs, ours, ("recomputed", "abs_diff", "allowed") if group in sampled else ("recomputed", "abs_diff"))
    assert len(committed["checks"]) == len(mine["checks"])
    assert same_up_to_replay(committed["toy"], mine["toy"])


def test_the_other_mean_m_columns_are_checked_and_blank_when_nothing_is_stored(report):
    checks = {c["name"]: c for c in report["checks"] if c["group"] == "pentagon readouts"}
    assert checks["pentagon base mean M over nonzero columns"]["recorded"] == pytest.approx(0.6312629115019032)
    shrunk = checks["pentagon scale mean M over currently stored columns"]  # halved, no column reaches norm 0.5
    assert shrunk["recomputed"] is None and shrunk["recorded"] is None and shrunk["ok"] is True
    assert kg.check("g", "n", 0.5, None)["ok"] is False


def test_a_run_without_the_checkpoint_does_not_replace_the_committed_report(tmp_path, capsys):
    before = COMMITTED.read_bytes()
    assert kg.main([]) == 0
    assert COMMITTED.read_bytes() == before
    assert "no report written" in capsys.readouterr().out
    assert kg.main(["--out", str(tmp_path)]) == 0
    partial = json.loads((tmp_path / "b1_known_geometry_recheck.json").read_text(encoding="utf-8"))
    assert partial["toy_checkpoint"] is None and partial["ok"] is True
    assert (tmp_path / "b1_known_geometry_recheck.md").exists()
    assert COMMITTED.read_bytes() == before


def test_a_checkpoint_with_another_hash_is_refused(tmp_path):
    wrong = tmp_path / "s29_r01.npz"
    np.savez(wrong, w=np.zeros((20, 100)))
    with pytest.raises(ValueError, match="SHA-256"):
        kg.load_inputs(wrong)
