"""scripts/set_b/week4_b2/b2_recheck.py: the count's adversarial-input norm ratio on every route, and the check that
every number in C4's file is reached by the recheck."""

import importlib.util

import pytest

from iuha import decision
from iuha.config import ROOT

spec = importlib.util.spec_from_file_location(
    "b2_recheck", ROOT / "scripts" / "set_b" / "week4_b2" / "b2_recheck.py")
b2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b2)

EPS = [0.0, 0.0, 0.0, 0.03, 0.03, 0.03]
ADVERSARIAL = [5.0, 5.0, 5.0, 6.0, 6.3, 6.0]


def inputs() -> dict:
    return {"models": [("t4", e, r) for e, r in zip(EPS, (0, 1, 2, 0, 1, 2))], "epsilons": EPS,
            "p_values": [10.0, 10.2, 9.8, 13.0, 13.4, 12.9], "g_values": [10.0, 10.1, 9.9, 12.0, 12.3, 11.8],
            "clean_norms": [5.0, 5.1, 4.9, 6.2, 6.0, 6.1], "adversarial_norms": ADVERSARIAL}


def test_the_count_carries_its_adversarial_norm_ratio_on_routes_a_b_and_c():
    want = decision.norm_ratio(ADVERSARIAL, EPS)
    for got in (b2.through_decision(inputs(), "count"), b2.independent(inputs(), "count")):
        assert got["norm_ratio_adversarial"] == pytest.approx(want, rel=1e-15)
        assert got["adversarial_mean_norms"] == ADVERSARIAL


def test_the_topk_error_has_no_adversarial_norm_ratio():
    assert "norm_ratio_adversarial" not in b2.through_decision(inputs(), "topk")
    assert "norm_ratio_adversarial" not in b2.independent(inputs(), "topk")


def test_a_number_in_c4s_file_that_no_route_reaches_is_reported():
    expected = {"norm_ratio": 1.2, "norm_ratio_adversarial": 1.1, "adversarial_mean_norms": [5.0, 6.0],
                "r_p": {"estimate": 1.0, "df": 10}, "status": "computed"}
    got = {"norm_ratio": 1.2, "r_p": {"estimate": 1.0, "df": 10}}
    assert b2.unreached(expected, got) == ["adversarial_mean_norms", "norm_ratio_adversarial"]


def test_text_and_empty_fields_need_no_route():
    assert b2.unreached({"measure": "count", "share": None, "pending": "not yet posted"}, {}) == []


def test_an_unreached_number_fails_the_recheck():
    routes = {route: dict.fromkeys(b2.PER_MODEL, 0.0) for route in ("A", "B", "C")}
    body = {"routes": routes, "models_match": True, "clean_norms": {"A": 0.0, "B": 0.0},
            "csv_normalized_vs_file": 0.0, "unreached": ["norm_ratio_adversarial"]}
    provenance = {"same_as_merge": True, "working_tree_clean": True}
    result = b2.verdicts({"count": body}, [], provenance, decision.LEVEL)
    assert result["checks"]["count.every_number_reached"] is False
    assert not result["agree"]
