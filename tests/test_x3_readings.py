"""Tests for src/iuha/x3_readings.py: X3's registered rule for each expected reading (prereg, December 5)."""

import pytest

from iuha import x3_readings as R


def test_direction_met_when_both_seeds_move_as_expected():
    assert R.direction({1001: -0.4, 1002: -0.1}, "falls") == "met"
    assert R.direction({1001: 2.0, 1002: 0.5}, "rises") == "met"


def test_direction_not_met_when_both_seeds_move_against():
    assert R.direction({1001: 0.4, 1002: 0.1}, "falls") == "not met"


def test_direction_mixed_when_the_seeds_disagree_or_one_is_zero():
    assert R.direction({1001: -0.4, 1002: 0.1}, "falls") == "mixed"
    assert R.direction({1001: -0.4, 1002: 0.0}, "falls") == "mixed"


def test_direction_needs_a_known_expectation_and_two_seeds():
    with pytest.raises(ValueError):
        R.direction({1001: 1.0, 1002: 1.0}, "changes")
    with pytest.raises(ValueError):
        R.direction({1001: 1.0}, "rises")


def test_unchanged_within_five_percent_of_the_baseline_at_both_seeds():
    base = {1001: 10.0, 1002: 20.0}
    assert R.unchanged({1001: 0.49, 1002: -0.99}, base) == "met"
    assert R.unchanged({1001: 0.51, 1002: 0.0}, base) == "not met"
    assert R.unchanged({1001: 0.5, 1002: 1.0}, base) == "met"          # exactly 5 percent is within


def test_identity_compares_the_two_seed_means_at_half_the_penalty():
    assert R.identity({1001: 74.0, 1002: 75.0}, {1001: 76.0, 1002: 74.5})["reading"] == "met"
    assert R.identity({1001: 70.0, 1002: 70.0}, {1001: 76.0, 1002: 74.5})["reading"] == "not met"   # mean -7.0 percent
    assert R.identity({1001: 95.0, 1002: 95.0}, {1001: 100.0, 1002: 100.0})["reading"] == "met"     # exactly 5 is within
    with pytest.raises(ValueError):
        R.identity({1001: 74.0}, {1001: 76.0})
    with pytest.raises(ValueError):
        R.identity({1001: 74.0, 1002: 75.0}, {1001: 76.0, 1003: 74.5})


def test_identity_is_read_on_the_mean_not_at_each_seed():
    """P5's own counts (p5_counts.csv): scale 2 against lambda = 0.05. Seed 1002 alone is at -4.9 percent."""
    got = R.identity({1001: 74.2121, 1002: 73.2582}, {1001: 73.8477, 1002: 77.0244})
    assert got["doubled_mean"] == pytest.approx(73.73515) and got["half_penalty_mean"] == pytest.approx(75.43605)
    assert got["relative_difference"] == pytest.approx(-0.02255, abs=1e-5) and got["reading"] == "met"
    assert got["relative_difference_at_each_seed"] == pytest.approx({1001: 0.004935, 1002: -0.048896}, abs=1e-5)
    one_seed_out = R.identity({1001: 74.0, 1002: 70.0}, {1001: 76.0, 1002: 74.5})     # seed 1002 is at -6.0 percent
    assert one_seed_out["reading"] == "met" and one_seed_out["relative_difference"] == pytest.approx(-0.04319, abs=1e-5)


def test_changes_are_paired_by_seed():
    assert R.changes({1001: 3.0, 1002: 5.0}, {1001: 1.0, 1002: 4.0}) == {1001: 2.0, 1002: 1.0}
    with pytest.raises(ValueError):
        R.changes({1001: 3.0}, {1002: 1.0})


def test_the_registered_table():
    t = R.EXPECTED
    assert t[("double", "count", "raw")] == "rises"
    for cond in ("rescale", "standardize"):
        assert t[("double", "count", cond)] == "unchanged"
    for cond in ("raw", "rescale", "standardize"):
        assert t[("double", "topk", cond)] == "unchanged"
        for name in ("tight_frame", "drop"):
            assert t[(name, "count", cond)] == "falls" and t[(name, "topk", cond)] == "falls"
    assert len(t) == 18


def test_pipeline_check_within_five_percent_of_p5():
    assert R.pipeline_check(52.366 * 1.049, 52.366)["met"]
    assert not R.pipeline_check(52.366 * 1.051, 52.366)["met"]


def test_classify_applies_each_registered_expectation():
    base = {1001: 50.0, 1002: 52.0}
    fell = R.classify("tight_frame", "count", "raw", {1001: 45.0, 1002: 49.0}, base)
    assert fell["expected"] == "falls" and fell["reading"] == "met" and fell["changes"] == {1001: -5.0, 1002: -3.0}
    same = R.classify("double", "topk", "standardize", {1001: 50.5, 1002: 52.0}, base)
    assert same["expected"] == "unchanged" and same["reading"] == "met"
    with pytest.raises(KeyError):
        R.classify("xhat", "count", "raw", base, base)                 # the baseline carries no expectation
