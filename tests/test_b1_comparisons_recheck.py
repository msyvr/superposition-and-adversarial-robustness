"""scripts/set_a/week9_b1/b1_comparisons_recheck.py: the second check of the comparisons' outcomes (week 9 B1)."""

import copy
import importlib.util
import json
import math

import pytest

from iuha import decision
from iuha.config import ROOT


def load(name: str, *parts: str):
    spec = importlib.util.spec_from_file_location(name, ROOT.joinpath("scripts", *parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


b1 = load("b1_comparisons_recheck", "set_a", "week9_b1", "b1_comparisons_recheck.py")
COMMITTED = ROOT / "scripts" / "set_a" / "week9_b1" / "b1_comparisons_recheck.json"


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


def test_t_quantile_is_the_closed_form_for_two_degrees_of_freedom():
    # With 2 df the t distribution's CDF is 1/2 + t / (2 sqrt(2 + t^2)), so its 97.5 percent point has a closed form.
    t = b1.t_975_two_df()
    assert t == pytest.approx(4.3026527297, rel=1e-10)
    assert t == pytest.approx(decision._t_quantile(2), rel=1e-9)
    assert 0.5 + t / (2 * math.sqrt(2 + t * t)) == pytest.approx(0.975, abs=1e-12)


def test_slope_interval_matches_decision_py_on_a_series():
    eps, values = [0, 1, 3, 5], [698.5, 720.4, 720.0, 703.4]
    mine = b1.slope_interval(eps, b1.normalized(values, eps))
    theirs = decision.slope_interval(eps, decision.normalize(values, eps))
    assert mine["estimate"] == pytest.approx(theirs.estimate, abs=1e-14)
    assert mine["low"] == pytest.approx(theirs.low, abs=1e-14)
    assert mine["high"] == pytest.approx(theirs.high, abs=1e-14)


def test_slope_interval_of_an_exact_line_has_zero_width():
    out = b1.slope_interval([0, 1, 4, 8], [1.0, 1.5, 3.0, 5.0])
    assert out["estimate"] == pytest.approx(0.5)
    assert out["high"] - out["low"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("eps, values", [([0, 1, 3], [1, 2, 3]), ([0, 1, 3, 5, 7], [1, 2, 3, 4, 5]), ([1, 1, 1, 1], [1, 2, 3, 4])])
def test_slope_interval_refuses_anything_but_four_distinct_points(eps, values):
    with pytest.raises(ValueError):
        b1.slope_interval(eps, values)


def test_normalized_divides_by_the_epsilon_zero_model_and_needs_one():
    assert b1.normalized([2.0, 3.0, 4.0, 1.0], [0, 1, 3, 5]) == (1.0, 1.5, 2.0, 0.5)
    with pytest.raises(ValueError):
        b1.normalized([2.0, 3.0, 4.0, 1.0], [1, 2, 3, 5])
    with pytest.raises(ValueError):
        b1.normalized([0.0, 3.0, 4.0, 1.0], [0, 1, 3, 5])


@pytest.mark.parametrize("low, high, expected", [(0.1, 0.3, "positive"), (-0.3, -0.1, "negative"), (-0.1, 0.3, "unresolved"),
                                                 (0.0, 0.3, "unresolved"), (-0.3, 0.0, "unresolved")])
def test_sign_is_supported_only_when_the_whole_interval_excludes_zero(low, high, expected):
    assert b1.sign_of({"estimate": (low + high) / 2, "low": low, "high": high}) == expected


@pytest.mark.parametrize("a, b, expected", [("positive", "negative", "opposite"), ("negative", "positive", "opposite"),
                                            ("negative", "negative", "matching"), ("positive", "positive", "matching"),
                                            ("unresolved", "negative", "unresolved"), ("positive", "unresolved", "unresolved"),
                                            ("unresolved", "unresolved", "unresolved")])
def test_call_follows_the_registered_rule(a, b, expected):
    assert b1.call_of(a, b) == expected


def iv(low, high):
    return {"estimate": (low + high) / 2, "low": low, "high": high}


@pytest.mark.parametrize("r_p, r_g, delta, sign, expected", [
    (iv(-0.1, 0.2), iv(0.1, 0.2), iv(-1, 1), 1, "not reproduced"),     # R_P unresolved
    (iv(-0.3, -0.2), iv(-0.3, -0.2), iv(-1, 1), 1, "not reproduced"),  # R_P on the other side
    (iv(-0.3, -0.2), iv(-0.4, -0.1), iv(-1, 1), -1, "remains"),
    (iv(0.2, 0.3), iv(-0.1, 0.1), iv(0.1, 0.2), 1, "changes under the control"),
    (iv(0.2, 0.3), iv(-0.1, 0.1), iv(-0.1, 0.2), 1, "inconclusive"),
])
def test_within_series_outcome_matches_the_registered_labels(r_p, r_g, delta, sign, expected):
    assert b1.within_series_outcome(r_p, r_g, delta, sign) == expected
    as_interval = [decision.Interval(x["estimate"], x["low"], x["high"], 2) for x in (r_p, r_g, delta)]
    assert decision.classify_activation(*as_interval, sign) == expected


def test_within_series_outcome_refuses_the_combination_the_rule_does_not_cover():
    with pytest.raises(ValueError, match="does not cover"):
        b1.within_series_outcome(iv(0.2, 0.3), iv(-0.3, -0.2), iv(-0.1, 0.2), 1)


def test_published_tally_is_read_from_the_calls_markdown():
    assert b1.published_tally("x\n0 opposite, 2 matching, 6 unresolved, of 8. More.") == {
        "opposite": 0, "matching": 2, "unresolved": 6}
    with pytest.raises(ValueError, match="tally"):
        b1.published_tally("no tally here")


@pytest.mark.parametrize("difference_sign, low, high, expected", [(1, -0.2, 0.1, True), (1, 0.1, 0.2, False),
                                                                  (-1, -0.2, 0.1, True), (-1, -0.2, -0.1, False)])
def test_late_decline_could_cross_only_toward_the_side_the_interval_reaches(difference_sign, low, high, expected):
    more, less = (0.03, 0.01) if difference_sign > 0 else (0.01, 0.03)
    entry = {"condition": "standardize", "declines": {"0": {"seeds": {"1001": more, "1002": more}},
                                                     "8": {"seeds": {"1001": less, "1002": less + 0.001}}}}
    row = b1.late_decline_row(entry, ["0", "8"], {"estimate": (low + high) / 2, "low": low, "high": high})
    assert row["longer_training_moves_slope"] == ("up" if difference_sign > 0 else "down")
    assert row["direction_could_cross_zero"] is expected
    assert row["refit"] is expected  # the difference, 0.02, is far above the seed spread, 0.0005


def test_late_decline_row_refuses_a_missing_epsilon_or_a_third_seed():
    interval = {"estimate": -0.1, "low": -0.2, "high": -0.05}
    with pytest.raises(ValueError, match="declines at"):
        b1.late_decline_row({"condition": "rescale", "declines": {"0": {"seeds": {"a": 1, "b": 2}}}}, ["0", "8"], interval)
    three = {"condition": "rescale", "declines": {e: {"seeds": {"a": 1, "b": 2, "c": 3}} for e in ("0", "8")}}
    with pytest.raises(ValueError, match="two seeds"):
        b1.late_decline_row(three, ["0", "8"], interval)


def test_seed_means_averages_the_two_seeds_of_each_model():
    text = ("l2_epsilon,measure,condition,k,seed,value,epochs_run,rule_epoch,dead_latents\n"
            "0,count,raw,,1001,10.0,,,\n0,count,raw,,1002,14.0,,,\n"
            "1,topk,rescale,16,1001,0.2,50,12,0\n1,topk,rescale,16,1002,0.4,50,12,0\n"
            "1,topk,rescale,8,1001,0.9,50,12,0\n1,topk,rescale,8,1002,0.9,50,12,0\n")
    means = b1.seed_means(text)
    assert means[("count_raw", 0)] == pytest.approx(12.0)
    assert means[("topk_rescale_k16", 1)] == pytest.approx(0.3)
    assert means[("topk_rescale_k8", 1)] == pytest.approx(0.9)


def test_seed_means_refuses_a_model_without_exactly_two_seeds():
    text = ("l2_epsilon,measure,condition,k,seed,value,epochs_run,rule_epoch,dead_latents\n"
            "0,count,raw,,1001,10.0,,,\n")
    with pytest.raises(ValueError, match="two seeds"):
        b1.seed_means(text)


@pytest.fixture(scope="module")
def inputs():
    return b1.load_inputs()


@pytest.fixture(scope="module")
def report(inputs):
    return b1.recheck(inputs)


def test_every_check_passes_on_the_committed_files(report):
    failed = [c["name"] for c in report["checks"] if not c["ok"]]
    assert failed == []
    assert report["passed"] == report["total"] == len(report["checks"])
    assert report["ok"] is True


def test_the_eight_calls_are_recomputed_and_tallied(report):
    assert len(report["calls"]) == 8
    tally = report["tally"]
    assert (tally["opposite"], tally["matching"], tally["unresolved"]) == (0, 2, 6)
    capacity = [c for c in report["calls"] if c["comparison"] == "capacity"]
    assert [c["call"] for c in capacity] == ["unresolved"] * 4
    matching = [(c["comparison"], c["measure"], c["condition"]) for c in report["calls"] if c["call"] == "matching"]
    assert matching == [("perturbation model", "topk", "P"), ("perturbation model", "topk", "G")]


def test_report_covers_the_intervals_the_calls_the_outcomes_and_the_late_decline(report):
    groups = {c["group"] for c in report["checks"]}
    assert groups == {"model values", "norm ratio", "interval", "within-series outcome", "calls file", "sign", "call",
                      "tally", "late decline"}
    # three input hashes, and per call the series order and two intervals of three numbers
    assert sum(c["group"] == "calls file" for c in report["checks"]) == 3 + 8 * (1 + 6)
    # three series x two measures x (r_p, r_g, delta) x (estimate, low, high)
    assert sum(c["group"] == "interval" for c in report["checks"]) == 54
    assert sum(c["group"] == "call" for c in report["checks"]) == 8


def test_a_changed_model_value_is_caught(inputs):
    changed = copy.deepcopy(inputs)
    changed["series"]["resnet18_linf"]["result"]["values"]["topk_rescale_k16"][3] *= 1.05
    report = b1.recheck(changed)
    assert report["ok"] is False
    assert any(not c["ok"] and c["group"] == "interval" for c in report["checks"])


def test_a_changed_recorded_call_is_caught(inputs):
    changed = copy.deepcopy(inputs)
    changed["sign_calls"]["calls"][0]["call"] = "matching"
    report = b1.recheck(changed)
    assert report["ok"] is False
    assert any(not c["ok"] and c["group"] == "call" for c in report["checks"])


def test_a_changed_per_seed_value_is_caught(inputs):
    changed = copy.deepcopy(inputs)
    changed["series"]["resnet50_l2"]["per_seed_csv"] = changed["series"]["resnet50_l2"]["per_seed_csv"].replace(
        "1235.7694113152718", "1235.0", 1)
    report = b1.recheck(changed)
    assert any(not c["ok"] and c["group"] == "model values" for c in report["checks"])


def test_a_stale_interval_in_the_calls_file_is_caught(inputs):
    changed = copy.deepcopy(inputs)
    changed["sign_calls"]["calls"][6]["series"][0]["interval"]["low"] -= 0.001  # same sign, so the call is unchanged
    report = b1.recheck(changed)
    assert {c["group"] for c in report["checks"] if not c["ok"]} == {"calls file"}


def test_a_missing_late_decline_condition_or_model_value_is_refused(inputs):
    changed = copy.deepcopy(inputs)
    changed["late_decline"]["checks"].pop()
    with pytest.raises(ValueError, match="late-decline conditions"):
        b1.recheck(changed)
    changed = copy.deepcopy(inputs)
    rows = changed["series"]["resnet50_l2"]["per_seed_csv"].splitlines()
    changed["series"]["resnet50_l2"]["per_seed_csv"] = "\n".join(r for r in rows if ",topk,rescale,32," not in r) + "\n"
    with pytest.raises(ValueError, match="model values"):
        b1.recheck(changed)


def test_committed_report_equals_a_rerun(report):
    committed = json.loads(COMMITTED.read_text(encoding="utf-8"))
    mine = json.loads(json.dumps(report))
    assert_same_checks(committed["checks"], mine["checks"])
    for key in ("inputs", "tolerance", "tally", "not_checked", "passed", "total", "ok"):
        assert committed[key] == mine[key], key
    for key in ("series", "calls", "late_decline", "t_975_two_df"):
        assert same_up_to_replay(committed[key], mine[key]), key
    assert committed.keys() == mine.keys()


def test_the_replay_comparison_allows_last_digits_and_nothing_else():
    check = {"group": "g", "name": "n", "recomputed": 0.4998701267096978, "recorded": 0.4998701267096979,
             "abs_diff": 1e-16, "ok": True}
    assert_same_checks([check], [{**check, "recomputed": 0.4998701267096979, "abs_diff": 0.0}])
    for changed in ({"recomputed": 0.4999}, {"recorded": 0.5}, {"ok": False}, {"name": "m"}):
        with pytest.raises(AssertionError):
            assert_same_checks([check], [{**check, **changed}])
    assert not same_up_to_replay({"a": 1}, {"a": 1.0})
