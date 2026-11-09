"""Tests for src/iuha/calibration.py (week 4 C3)."""

import math

import pytest

from iuha import calibration as K

P5 = {0.5: 35.39, 1.0: 54.59, 2.0: 74.80, 4.0: 103.98}       # P5's measured means, lambda = 0.1


def test_norm_ratio():
    assert K.norm_ratio([2.0, 4.0], [1.0, 2.0]) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        K.norm_ratio([], [1.0])
    with pytest.raises(ValueError):
        K.norm_ratio([1.0], [0.0])


def test_curve_at_grid_points_is_exact():
    for c, v in P5.items():
        assert K.curve_at(P5, c) == pytest.approx(v)


def test_curve_is_linear_in_log_c():
    # halfway in log c between 1 and 2 is sqrt(2): the count is the average of the two
    assert K.curve_at(P5, math.sqrt(2)) == pytest.approx((54.59 + 74.80) / 2)
    # a quarter of the way from 2 to 4 in log c
    assert K.curve_at(P5, 2 * 2 ** 0.25) == pytest.approx(74.80 + 0.25 * (103.98 - 74.80))


def test_curve_outside_grid_raises():
    with pytest.raises(ValueError, match="rerun P5"):
        K.curve_at(P5, 4.5)
    with pytest.raises(ValueError, match="rerun P5"):
        K.curve_at(P5, 0.4)


def test_predicted_change_inside():
    r = K.predicted_change(P5, 2.0)
    assert r["inside_grid"] and r["action"] is None
    assert r["predicted_change"] == pytest.approx(74.80 - 54.59)
    assert r["predicted_relative_change"] == pytest.approx(74.80 / 54.59 - 1)


def test_predicted_change_at_one_is_zero():
    assert K.predicted_change(P5, 1.0)["predicted_change"] == pytest.approx(0.0)


def test_predicted_change_outside_says_rerun():
    r = K.predicted_change(P5, 5.0)
    assert not r["inside_grid"] and r["predicted_change"] is None and "rerun P5" in r["action"]


def test_predicted_change_needs_c_one():
    with pytest.raises(ValueError):
        K.predicted_change({0.5: 1.0, 2.0: 2.0}, 1.0)


def test_rule_sign_only_below_half():
    assert K.apply_rule(4.0, 10.0)["scale_accounts_at_most_for_sign"] is True       # 0.4
    assert K.apply_rule(5.0, 10.0)["scale_accounts_at_most_for_sign"] is False      # exactly half
    assert K.apply_rule(12.0, 10.0)["scale_accounts_at_most_for_sign"] is False


def test_rule_opposite_sign_counts_as_below_half():
    assert K.apply_rule(-3.0, 10.0)["scale_accounts_at_most_for_sign"] is True
    assert K.apply_rule(-6.0, -10.0)["fraction"] == pytest.approx(0.6)            # both negative: 0.6


def test_rule_zero_observed_raises():
    with pytest.raises(ValueError):
        K.apply_rule(1.0, 0.0)


def test_read_p5_curve(tmp_path):
    p = tmp_path / "p5_counts.csv"
    p.write_text("kind,c,lambda,mean,sd,n,fits\n"
                 "scale,0.5,0.1,35.39,0.58,5,x\nscale,1.0,0.1,54.59,1.39,5,x\n"
                 "lambda,1.0,0.2,35.17,0.1,5,x\n", encoding="utf-8")
    assert K.read_p5_curve(p) == {0.5: 35.39, 1.0: 54.59}


def test_calibrate_end_to_end():
    r = K.calibrate(P5, norms_eps003=[2.0, 2.0, 2.0], norms_eps0=[1.0, 1.0, 1.0],
                    counts_eps003=[90.0, 92.0, 94.0], counts_eps0=[54.0, 55.0, 56.0])
    assert r["ratio"] == pytest.approx(2.0)
    assert r["observed_change"] == pytest.approx(37.0)
    assert r["rule"]["fraction"] == pytest.approx((74.80 - 54.59) / 37.0)
    assert r["rule"]["scale_accounts_at_most_for_sign"] is False


def test_calibrate_outside_grid_has_no_rule():
    r = K.calibrate(P5, [5.0], [1.0], [100.0], [50.0])
    assert "rule" not in r and "rerun P5" in r["prediction"]["action"]
