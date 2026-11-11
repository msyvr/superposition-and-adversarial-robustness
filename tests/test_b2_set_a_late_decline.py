"""scripts/set_a/week5_b2/b2_set_a_late_decline.py: set (a)'s TopK fits' late decline by ε, against set (b)'s."""

import importlib.util
import json

import pytest

from iuha.config import ROOT


def load(name: str, *parts: str):
    spec = importlib.util.spec_from_file_location(name, ROOT.joinpath("scripts", *parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


b2a = load("b2_set_a_late_decline", "set_a", "week5_b2", "b2_set_a_late_decline.py")
b2b = load("b2_topk_late_decline", "set_b", "week4_b2", "b2_topk_late_decline.py")
COMMITTED = ROOT / "scripts" / "set_a" / "week5_b2" / "b2_set_a_late_decline.json"


def losses(at_41: float, at_50: float) -> list[float]:
    """Fifty falling epochs whose 41st and 50th losses are the given ones (epoch 40 differs from epoch 41)."""
    early = [2.0 - 0.01 * i for i in range(40)]
    late = [at_41 - (at_41 - at_50) * i / 9 for i in range(10)]
    return early + late


def fit(at_41: float, at_50: float, rule_epoch: int | None = 12, epochs_run: int = 50) -> dict:
    return {"epochs_run": epochs_run, "rule_epoch": rule_epoch, "epoch_losses": losses(at_41, at_50)}


def models(declines: dict) -> dict:
    """{"eps_<e>": {condition: {seed: fit}}} from {eps: (decline at seed 1001, decline at seed 1002)}."""
    return {f"eps_{e}": {c: {s: fit(1.0, 1.0 - d) for s, d in zip(b2a.SEEDS, pair, strict=True)}
                         for c in b2a.CONDITIONS}
            for e, pair in declines.items()}


def flat() -> dict:
    return models({e: (0.02, 0.02) for e in b2a.EPSILONS})


def replace_fit(m: dict, eps: int, condition: str, seed: str, new) -> dict:
    return {**m, f"eps_{eps}": {**m[f"eps_{eps}"], condition: {**m[f"eps_{eps}"][condition], seed: new}}}


def per_seed_rows(rule_epoch: int = 12) -> list[dict]:
    return [{"l2_epsilon": str(e), "measure": "topk", "condition": c, "k": "16", "seed": s, "epochs_run": "50",
             "rule_epoch": str(rule_epoch)}
            for e in b2a.EPSILONS for c in b2a.CONDITIONS for s in b2a.SEEDS]


def test_the_late_decline_is_the_relative_drop_from_epoch_41_to_epoch_50():
    assert b2a.late_decline(losses(0.40, 0.39)) == pytest.approx(0.025, rel=1e-12)


def test_the_late_decline_is_set_bs_quantity():
    curve = [1.0 / (1 + 0.05 * i) + 0.001 * (i % 3) for i in range(50)]
    assert b2a.late_decline(curve) == b2b.late_decline(curve)
    assert (b2a.FIRST, b2a.LAST) == (b2b.FIRST, b2b.LAST)


def test_the_summary_takes_each_epsilons_mean_and_the_mean_seed_spread():
    declines = {0: (0.020, 0.022), 1: (0.024, 0.024), 3: (0.026, 0.030), 5: (0.025, 0.025)}
    s = b2a.summarize(models(declines), "standardize")
    assert s["by_epsilon"]["0"]["mean"] == pytest.approx(0.021)
    assert s["by_epsilon"]["3"]["mean"] == pytest.approx(0.028)
    assert s["seed_spread_mean"] == pytest.approx((0.002 + 0.0 + 0.004 + 0.0) / 4)
    assert s["seed_spread_max"] == pytest.approx(0.004)
    assert s["between_epsilon_range"] == pytest.approx(0.028 - 0.021)
    assert s["lowest_minus_highest_epsilon"] == pytest.approx(0.021 - 0.025)
    assert s["range_over_seed_spread"] == pytest.approx(0.007 / 0.0015)
    assert (s["fits_falling_every_epoch"], s["fits"]) == (8, 8)


def test_a_fit_that_rises_in_the_window_is_not_counted_as_falling():
    rising = {**fit(1.0, 0.98), "epoch_losses": losses(1.0, 0.98)[:45] + [1.5] + losses(1.0, 0.98)[46:]}
    s = b2a.summarize(replace_fit(flat(), 3, "rescale", "1002", rising), "rescale")
    assert s["fits_falling_every_epoch"] == 7


def test_no_seed_spread_leaves_the_ratio_uncomputed_and_counts_as_large():
    s = b2a.summarize(models({0: (0.02, 0.02), 1: (0.03, 0.03), 3: (0.02, 0.02), 5: (0.02, 0.02)}), "rescale")
    assert s["range_over_seed_spread"] is None
    assert b2a.compare(s, {"range_over_seed_spread": 5.9, "eps0_minus_eps003": 0.01})["as_large_as_set_b"] is True


def test_a_ratio_below_set_bs_needs_no_refit_and_one_at_or_above_it_does():
    set_b = {"range_over_seed_spread": 5.9, "eps0_minus_eps003": 0.0245}
    summary = {"condition": "rescale", "range_over_seed_spread": 2.0, "lowest_minus_highest_epsilon": -0.001}
    below = b2a.compare(summary, set_b)
    above = b2a.compare({**summary, "range_over_seed_spread": 5.9}, set_b)
    assert below == {"condition": "rescale", "set_a_ratio": 2.0, "set_b_ratio": 5.9,
                     "set_a_lowest_minus_highest": -0.001, "set_b_lowest_minus_highest": 0.0245,
                     "as_large_as_set_b": False}
    assert above["as_large_as_set_b"] is True
    assert b2a.refit_needed([below]) is False
    assert b2a.refit_needed([below, above]) is True


def test_set_bs_summary_is_read_at_k_16_and_its_result_is_checked():
    good = {"problems": [], "epochs": [41, 50],
            "summaries": [{"condition": "standardize", "k": 8, "range_over_seed_spread": 2.4},
                          {"condition": "standardize", "k": 16, "range_over_seed_spread": 17.0},
                          {"condition": "rescale", "k": 16, "range_over_seed_spread": 5.9}]}
    assert b2a.set_b_summary(good, "standardize")["range_over_seed_spread"] == 17.0
    assert b2a.set_b_problems(good) == []
    bad = {**good, "problems": ["x"], "epochs": [31, 40], "summaries": good["summaries"][:2]}
    assert b2a.set_b_problems(bad) == ["set (b)'s result records problems", "set (b)'s window is [31, 40], not [41, 50]",
                                       "set (b)'s result has no single k = 16 rescale summary"]


def test_well_formed_fits_have_no_problems():
    assert b2a.fit_problems(flat(), per_seed_rows()) == []


def test_short_missing_and_disagreeing_fits_are_each_reported():
    short = replace_fit(flat(), 1, "rescale", "1001", fit(1.0, 0.98, epochs_run=14))
    missing = {**flat(), "eps_3": {**flat()["eps_3"], "standardize": {"1001": fit(1.0, 0.98)}}}
    no_model = {k: v for k, v in flat().items() if k != "eps_5"}
    assert b2a.fit_problems(short, per_seed_rows()) == ["eps_1/rescale/1001: epochs_run 14"]
    assert b2a.fit_problems(missing, per_seed_rows()) == ["eps_3/standardize: seeds ['1001']"]
    assert b2a.fit_problems(no_model, per_seed_rows()) == ["eps_5/standardize: seeds []", "eps_5/rescale: seeds []"]
    disagrees = b2a.fit_problems(flat(), per_seed_rows(rule_epoch=13))
    assert len(disagrees) == len(b2a.EPSILONS) * len(b2a.CONDITIONS) * len(b2a.SEEDS)
    assert disagrees[0] == "eps_0/standardize/1001: rule epoch 12, the per-seed file's 13"


@pytest.mark.parametrize("bad_losses", [
    losses(1.0, 0.98)[:49] + [float("nan")],
    losses(1.0, 0.98)[:49] + [float("inf")],
    losses(1.0, 0.98)[:40] + [0.0] + losses(1.0, 0.98)[41:],
    losses(1.0, 0.98)[:49],
    None,
    [str(x) for x in losses(1.0, 0.98)],
])
def test_losses_that_are_not_fifty_finite_positive_numbers_are_reported(bad_losses):
    bad = replace_fit(flat(), 0, "standardize", "1002", {**fit(1.0, 0.98), "epoch_losses": bad_losses})
    assert b2a.fit_problems(bad, per_seed_rows()) == [
        "eps_0/standardize/1002: epoch_losses are not 50 finite positive numbers"]


def test_a_missing_rule_epoch_matches_an_empty_cell_and_a_malformed_one_is_reported():
    rows = [{**r, "rule_epoch": ""} if (r["l2_epsilon"], r["condition"], r["seed"]) == ("1", "rescale", "1002")
            else r for r in per_seed_rows()]
    assert b2a.fit_problems(replace_fit(flat(), 1, "rescale", "1002", fit(1.0, 0.98, rule_epoch=None)), rows) == []
    malformed = replace_fit(flat(), 1, "rescale", "1002", {**fit(1.0, 0.98), "rule_epoch": "12"})
    assert b2a.fit_problems(malformed, per_seed_rows()) == ["eps_1/rescale/1002: rule_epoch '12'"]


def test_duplicated_missing_or_short_per_seed_rows_are_reported():
    rows = per_seed_rows()
    duplicated = rows + [rows[0]]
    short = [{**r, "epochs_run": "14"} if i == 3 else r for i, r in enumerate(rows)]
    assert b2a.fit_problems(flat(), duplicated)[0] == "per-seed file: 17 k = 16 TopK rows, 16 distinct, 16 expected"
    assert b2a.fit_problems(flat(), rows[1:])[0] == "per-seed file: 15 k = 16 TopK rows, 15 distinct, 16 expected"
    assert b2a.fit_problems(flat(), short) == ["per-seed file eps_0/rescale/1002: epochs_run '14'"]


def test_the_verdict_names_each_case():
    assert b2a.verdict({"refit_needed": None}).startswith("Not computed")
    assert b2a.verdict({"refit_needed": True}).startswith("At or above set (b)'s ratio")
    assert b2a.verdict({"refit_needed": False}).startswith("Below set (b)'s ratio")


def test_the_committed_files_check_out_sit_below_set_bs_ratio_and_match_the_committed_result():
    result = b2a.run(b2a.SET_A_REF, b2a.SET_B_REF)
    assert result["problems"] == []
    assert [c["condition"] for c in result["comparisons"]] == list(b2a.CONDITIONS)
    assert all(c["set_a_ratio"] < c["set_b_ratio"] for c in result["comparisons"])
    assert result["refit_needed"] is False
    assert result == json.loads(COMMITTED.read_text(encoding="utf-8"))
