"""The decision rule (week 2, task B5; set (c) and the adversarial-input norm ratio, week 4, task B5): every outcome,
the intervals against scipy, and the uncovered combination."""

import numpy as np
import pytest
from scipy import stats

from iuha.decision import (
    CHANGES,
    INCONCLUSIVE,
    NOT_REPRODUCED,
    REMAINS,
    SCALE_ARTIFACT,
    SET_C_PUBLISHED_SIGN,
    Interval,
    UncoveredOutcome,
    activation_outcome,
    classify_activation,
    normalize,
    set_c_outcome,
    slope_interval,
    toy_count_differences,
    weight_measure_outcome,
    welch_interval,
)

# Twelve models, three runs at each ε, as set (b). Residual patterns A and B sum to zero within every ε, so they are
# orthogonal to the constant and to ε: a value line(slope) has a least-squares slope of exactly slope, its ε = 0 mean
# is exactly the intercept, and scale sets only the interval's width (half-width about 51.5 × scale at df = 10).
EPS = [0.0] * 3 + [0.01] * 3 + [0.02] * 3 + [0.03] * 3
A = [1, -1, 0] * 4
B = [0, 1, -1] * 4
NORMS = [5.0] * 3 + [5.5] * 3 + [6.0] * 3 + [7.0] * 3


def line(slope, residual=A, scale=0.1, intercept=1.0):
    return [intercept + slope * e + scale * r for e, r in zip(EPS, residual, strict=True)]


# --- the building blocks ---------------------------------------------------------------------------------------------


def test_slope_interval_matches_scipy_linregress():
    rng = np.random.default_rng(0)
    x = np.repeat([0.0, 0.01, 0.02, 0.03, 0.04], 4)
    y = 1 + 50 * x + rng.normal(0, 0.2, x.size)
    fit = stats.linregress(x, y)
    interval = slope_interval(x, y)
    half = stats.t.ppf(0.975, x.size - 2) * fit.stderr
    assert interval.estimate == pytest.approx(fit.slope)
    assert (interval.low, interval.high) == (pytest.approx(fit.slope - half), pytest.approx(fit.slope + half))
    assert interval.df == x.size - 2


@pytest.mark.parametrize("n, df", [(12, 10), (20, 18), (6, 4)])
def test_slope_degrees_of_freedom_are_models_minus_two(n, df):
    """Twelve models (three runs per ε), twenty (five per ε), and the six-model endpoint fallback."""
    x = np.linspace(0, 0.03, n)
    assert slope_interval(x, 1 + x + np.sin(np.arange(n))).df == df


def test_normalize_divides_by_the_mean_of_the_eps_zero_models():
    assert normalize([2.0, 4.0, 9.0], [0.0, 0.0, 0.03]) == pytest.approx((2 / 3, 4 / 3, 3.0))


@pytest.mark.parametrize("values, eps", [([1.0, 2.0], [0.01, 0.02]), ([1.0, -1.0, 3.0], [0.0, 0.0, 0.01])])
def test_normalize_refuses_without_a_usable_eps_zero_mean(values, eps):
    with pytest.raises(ValueError):
        normalize(values, eps)


def test_welch_interval_matches_scipy():
    a, b = [1.0, 1.4, 0.9, 1.3, 1.1], [2.0, 2.5, 1.7, 2.2, 2.4, 1.9]
    expected = stats.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
    interval = welch_interval(a, b)
    assert interval.estimate == pytest.approx(np.mean(a) - np.mean(b))
    assert (interval.low, interval.high) == (pytest.approx(expected.low), pytest.approx(expected.high))


@pytest.mark.parametrize(
    "call",
    [
        lambda: slope_interval([[0.0, 1.0]], [[1.0, 2.0]]),  # not one-dimensional
        lambda: slope_interval([0.0, 1.0, 2.0], [1.0, 2.0]),  # unequal lengths
        lambda: slope_interval([0.0, 1.0], [1.0, 2.0]),  # fewer than three points
        lambda: slope_interval([0.01, 0.01, 0.01], [1.0, 2.0, 3.0]),  # ε never varies
        lambda: welch_interval([1.0], [1.0, 2.0]),  # one value on a side
        lambda: activation_outcome(line(100), line(80, B), EPS, 1, [0.0] * 3 + NORMS[3:]),  # ε = 0 norms zero
        lambda: toy_count_differences(
            {arm: {"raw": NOISE, "rescale": NOISE[:-1], "standardize": NOISE} for arm in ("standard", "adversarial")},
            {"standard": NOISE, "adversarial": NOISE}, {"standard": NOISE, "adversarial": NOISE}),  # unpaired Δ
    ],
)
def test_building_blocks_refuse_what_they_cannot_compute(call):
    with pytest.raises(ValueError):
        call()


def test_interval_side():
    assert Interval(1.0, 0.5, 1.5, 10).side() == 1
    assert Interval(-1.0, -1.5, -0.5, 10).side() == -1
    assert Interval(0.1, -0.5, 0.7, 10).side() == 0


def test_an_interval_ending_at_zero_includes_it():
    assert Interval(1.0, 0.0, 2.0, 10).side() == 0
    assert Interval(-1.0, -2.0, 0.0, 10).side() == 0


def test_an_interval_with_an_undefined_end_refuses_to_say_which_side_it_is_on():
    with pytest.raises(ValueError, match="not a number"):
        Interval(1.0, float("nan"), 2.0, 10).side()


def test_welch_interval_of_two_constant_samples_is_their_exact_difference():
    """A reported readout can be constant: B1's standard arm stores exactly 40 features at every restart for S from
    0.51 to 0.70. The difference is then known exactly, and the outcome beside it must still be decided."""
    interval = welch_interval([40.0] * 10, [38.0] * 10)
    assert (interval.estimate, interval.low, interval.high) == (2.0, 2.0, 2.0)
    assert interval.side() == 1


def test_slope_interval_is_exact_on_a_perfect_fit():
    """The standard error comes from the residuals, so a fit with none has a zero-width interval."""
    interval = slope_interval([0.0, 0.01, 0.02, 0.03], [1.0, 2.0, 3.0, 4.0])
    assert interval.estimate == pytest.approx(100.0)
    assert interval.high - interval.low == pytest.approx(0.0, abs=1e-9)


# --- activation measures --------------------------------------------------------------------------------------------


def test_remains():
    result = activation_outcome(line(100), line(80, B), EPS, published_sign=1, clean_norms=NORMS)
    assert result.outcome == REMAINS
    assert result.share == pytest.approx(0.2)  # Δ / R_P = (100 − 80) / 100


def test_changes_under_the_control_with_r_g_exactly_zero_by_construction():
    result = activation_outcome(line(100), line(0, B), EPS, published_sign=1, clean_norms=NORMS)
    assert result.r_g.estimate == pytest.approx(0.0, abs=1e-9)
    assert result.r_g.side() == 0
    assert result.delta.side() == 1
    assert result.outcome == CHANGES
    assert result.share is None


def test_changes_under_the_control_when_r_g_lies_on_the_opposite_side():
    result = activation_outcome(line(100), line(-50, B), EPS, published_sign=1, clean_norms=NORMS)
    assert result.r_g.side() == -1
    assert result.outcome == CHANGES


@pytest.mark.parametrize("p_slope", [0.0, -100.0])
def test_not_reproduced_when_r_p_includes_zero_or_has_the_opposite_sign(p_slope):
    result = activation_outcome(line(p_slope), line(80, B), EPS, published_sign=1, clean_norms=NORMS)
    assert result.outcome == NOT_REPRODUCED


def test_inconclusive():
    """R_G's slope equals R_P's but its interval is wide; P − G has slope zero, so Δ includes zero."""
    result = activation_outcome(line(100), line(100, B, scale=3.0), EPS, published_sign=1, clean_norms=NORMS)
    assert result.r_p.side() == 1 and result.r_g.side() == 0 and result.delta.side() == 0
    assert result.outcome == INCONCLUSIVE


def test_a_falling_published_sign_mirrors_a_rising_one():
    """The TopK error's published sign is negative, and the primary reads the TopK error: every outcome at -1."""
    falling = activation_outcome(line(-100), line(-80, B), EPS, published_sign=-1, clean_norms=NORMS)
    assert falling.outcome == REMAINS
    assert activation_outcome(line(-100), line(-80, B), EPS, 1, NORMS).outcome == NOT_REPRODUCED
    assert activation_outcome(line(-100), line(0, B), EPS, -1, NORMS).outcome == CHANGES
    assert activation_outcome(line(-100), line(50, B), EPS, -1, NORMS).outcome == CHANGES
    assert activation_outcome(line(-100), line(-100, B, scale=3.0), EPS, -1, NORMS).outcome == INCONCLUSIVE
    assert activation_outcome(line(0), line(-80, B), EPS, -1, NORMS).outcome == NOT_REPRODUCED


def test_delta_is_r_p_minus_r_g():
    rng = np.random.default_rng(1)
    p = [1 + 80 * e + rng.normal(0, 0.3) for e in EPS]
    g = [1 + 30 * e + rng.normal(0, 0.3) for e in EPS]
    result = activation_outcome(p, g, EPS, published_sign=1, clean_norms=NORMS)
    assert result.delta.estimate == pytest.approx(result.r_p.estimate - result.r_g.estimate)


def test_each_condition_is_normalized_by_its_own_eps_zero_mean():
    """Multiplying every G value by a constant changes nothing: the global rescale's own ε = 0 mean absorbs it."""
    once = activation_outcome(line(100), line(80, B), EPS, 1, NORMS)
    scaled = activation_outcome(line(100), [7 * v for v in line(80, B)], EPS, 1, NORMS)
    assert scaled.r_g.estimate == pytest.approx(once.r_g.estimate)
    assert scaled.outcome == once.outcome


def test_norm_ratio_is_the_largest_eps_models_over_the_eps_zero_models():
    result = activation_outcome(line(100), line(80, B), EPS, 1, NORMS)
    assert result.norm_ratio == pytest.approx(7.0 / 5.0)


def test_norm_ratio_reads_the_eps_ends_not_the_smallest_and_largest_norms():
    """Norms that do not rise with ε: the ratio is still the largest-ε models' over the ε = 0 models'."""
    norms = [5.0] * 3 + [3.0] * 3 + [9.0] * 3 + [4.0] * 3
    assert activation_outcome(line(100), line(80, B), EPS, 1, norms).norm_ratio == pytest.approx(4.0 / 5.0)


def test_the_uncovered_combination_raises_with_its_values():
    """R_P reproduced, R_G on the opposite side, Δ including zero. With Δ the paired slope it cannot arise from data
    (Δ's half-width is at most the sum of the other two), so it is built from intervals directly."""
    r_p, r_g, delta = Interval(1.0, 0.5, 1.5, 10), Interval(-1.0, -1.5, -0.5, 10), Interval(2.0, -1.0, 5.0, 10)
    with pytest.raises(UncoveredOutcome, match="R_P"):
        classify_activation(r_p, r_g, delta, published_sign=1)


ADVERSARIAL_NORMS = [8.0] * 3 + [8.5] * 3 + [9.0] * 3 + [10.0] * 3


def test_the_adversarial_input_norm_ratio_is_reported_beside_the_clean_one():
    """The count's adversarial-input ratio (the proposal's decision rule): the largest-ε models over the ε = 0
    models, from the adversarial-input norms, and it changes neither the clean ratio nor the outcome."""
    without = activation_outcome(line(100), line(80, B), EPS, 1, NORMS)
    result = activation_outcome(line(100), line(80, B), EPS, 1, NORMS, adversarial_norms=ADVERSARIAL_NORMS)
    assert result.norm_ratio_adversarial == pytest.approx(10.0 / 8.0)
    assert result.norm_ratio == pytest.approx(7.0 / 5.0)
    assert (result.outcome, result.r_p, result.r_g, result.delta) == (
        without.outcome, without.r_p, without.r_g, without.delta)


def test_the_adversarial_input_norm_ratio_is_absent_when_no_adversarial_norms_are_given():
    """The TopK error is measured on clean inputs only, so it has no adversarial-input ratio."""
    assert activation_outcome(line(100), line(80, B), EPS, 1, NORMS).norm_ratio_adversarial is None


@pytest.mark.parametrize(
    "change",
    [{"published_sign": 0}, {"epsilons": EPS[:-1]}, {"clean_norms": NORMS[:-1]}, {"g_values": line(80)[:-1]},
     {"p_values": [float("nan")] + line(100)[1:]}, {"adversarial_norms": ADVERSARIAL_NORMS[:-1]},
     {"adversarial_norms": [0.0] * 3 + ADVERSARIAL_NORMS[3:]}],
)
def test_activation_outcome_refuses_malformed_input(change):
    arguments = {"p_values": line(100), "g_values": line(80, B), "epsilons": EPS, "published_sign": 1,
                 "clean_norms": NORMS, **change}
    with pytest.raises(ValueError):
        activation_outcome(**arguments)


# --- the toy's weight measures --------------------------------------------------------------------------------------

NOISE = list(np.linspace(-0.01, 0.01, 10))  # ten restarts; Welch half-widths about 0.006


def arms(standard, adversarial, penalty):
    return {"standard": [standard + n for n in NOISE], "adversarial": [adversarial + n for n in NOISE],
            "penalty": [penalty + n for n in NOISE[::-1]]}


def weight(measure, vulnerability):
    return weight_measure_outcome(measure, vulnerability, fixed_energy=arms(0.5, 0.45, 0.48),
                                  stored_count=arms(98, 90, 92))


def test_weight_measure_scale_artifact():
    """FPD falls under adversarial training; the penalty arm, at the adversarial arm's FPD, is as robust."""
    result = weight(arms(5.0, 4.0, 4.0), arms(1.3, 1.1, 1.1))
    assert result.reproduction.side() == -1
    assert result.outcome == SCALE_ARTIFACT


def test_weight_measure_remains():
    assert weight(arms(5.0, 4.0, 4.0), arms(1.3, 0.9, 1.1)).outcome == REMAINS


def test_weight_measure_not_reproduced():
    assert weight(arms(5.0, 5.0, 4.0), arms(1.3, 0.9, 1.1)).outcome == NOT_REPRODUCED
    assert weight(arms(5.0, 6.0, 4.0), arms(1.3, 0.9, 1.1)).outcome == NOT_REPRODUCED


def test_weight_measure_inconclusive():
    """Reproduced, but the penalty arm is no more robust than the standard arm and no less than the adversarial."""
    assert weight(arms(5.0, 4.0, 4.0), arms(1.3, 1.3, 1.3)).outcome == INCONCLUSIVE


def test_an_adversarial_arm_more_vulnerable_than_the_penalty_arm_is_a_scale_artifact_not_remains():
    """The frozen rule (docs/prereg.md, a0564d7): adversarial-minus-penalty "includes zero or lies on the side of higher
    vulnerability". Matching the norm alone then gives at least the adversarial arm's gain."""
    assert weight(arms(5.0, 4.0, 4.0), arms(1.3, 1.2, 1.1)).outcome == SCALE_ARTIFACT


def test_an_adversarial_arm_more_vulnerable_than_the_penalty_arm_is_inconclusive_when_the_penalty_arm_gains_nothing():
    """Remains needs adversarial-minus-penalty below zero, and scale artifact needs penalty-minus-standard below zero;
    with neither, the outcome falls to 'otherwise'."""
    assert weight(arms(5.0, 4.0, 4.0), arms(1.0, 1.3, 1.1)).outcome == INCONCLUSIVE


def test_a_penalty_arm_more_vulnerable_than_the_standard_arm_is_inconclusive_not_a_scale_artifact():
    """Scale artifact needs penalty-minus-standard below zero (matching the norm reproduces the gain), not merely
    away from zero."""
    assert weight(arms(5.0, 4.0, 4.0), arms(1.0, 1.2, 1.2)).outcome == INCONCLUSIVE


def test_a_constant_reported_readout_does_not_block_the_outcome():
    result = weight_measure_outcome(arms(5.0, 4.0, 4.0), arms(1.3, 1.1, 1.1), arms(0.5, 0.45, 0.48),
                                    stored_count={arm: [40.0] * 10 for arm in ("standard", "adversarial", "penalty")})
    assert result.outcome == SCALE_ARTIFACT
    assert result.stored_count_adv_minus_pen.estimate == 0.0


def test_weight_measure_reports_its_intervals_beside_the_outcome():
    result = weight(arms(5.0, 4.0, 4.0), arms(1.3, 1.1, 1.1))
    assert result.reproduction.estimate == pytest.approx(-1.0)
    assert result.vulnerability_adv_minus_pen.estimate == pytest.approx(0.0, abs=1e-12)
    assert result.vulnerability_pen_minus_std.estimate == pytest.approx(-0.2)
    assert result.fixed_energy_adv_minus_pen.estimate == pytest.approx(-0.03)
    assert result.fixed_energy_pen_minus_std.estimate == pytest.approx(-0.02)
    assert result.stored_count_adv_minus_pen.estimate == pytest.approx(-2.0)


def test_weight_measure_refuses_a_missing_arm():
    with pytest.raises(ValueError, match="arms"):
        weight_measure_outcome({"standard": NOISE, "adversarial": NOISE}, arms(1, 1, 1), arms(1, 1, 1), arms(1, 1, 1))


# --- the toy's count ------------------------------------------------------------------------------------------------


def test_toy_count_differences_per_condition_and_delta():
    shuffled = NOISE[::-1]  # the rescaled counts' own noise, so Δ per model varies, as with real fits
    counts = {
        "standard": {"raw": [30 + n for n in NOISE], "rescale": [30 + n for n in shuffled],
                     "standardize": [40 + n for n in NOISE]},
        "adversarial": {"raw": [25 + n for n in NOISE], "rescale": [28 + n for n in shuffled],
                        "standardize": [41 + n for n in NOISE]},
    }
    result = toy_count_differences(counts, stored_count={"standard": [98 + n for n in NOISE],
                                                         "adversarial": [90 + n for n in NOISE]},
                                   fixed_energy={"standard": [0.5 + n for n in NOISE],
                                                 "adversarial": [0.45 + n for n in NOISE]})
    assert result.count_adv_minus_std["raw"].estimate == pytest.approx(-5.0)
    assert result.count_adv_minus_std["rescale"].estimate == pytest.approx(-2.0)
    assert result.count_adv_minus_std["standardize"].estimate == pytest.approx(1.0)
    assert result.stored_count_adv_minus_std.estimate == pytest.approx(-8.0)
    assert result.fixed_energy_adv_minus_std.estimate == pytest.approx(-0.05)
    # Δ per model is raw − rescale: 0 in the standard arm, −3 in the adversarial arm
    assert result.delta_adv_minus_std.estimate == pytest.approx(-3.0)


def test_toy_count_refuses_a_missing_condition():
    with pytest.raises(ValueError, match="conditions"):
        toy_count_differences({"standard": {"raw": NOISE}, "adversarial": {"raw": NOISE}},
                              {"standard": NOISE, "adversarial": NOISE}, {"standard": NOISE, "adversarial": NOISE})


# --- set (c): robust against non-robust training data ---------------------------------------------------------------

# Three seeds per group. SEED and SEED_G each sum to zero, so a group's mean is exactly its center, and scale sets only
# the Welch interval's width: a half-width of about 2.27 × scale / (the non-robust center) after normalization, at
# df 4. G's pattern differs from P's, so each model's P - G varies and Δ's interval has a real width.
SEED = [1.0, -1.0, 0.0]
SEED_G = [0.0, 1.0, -1.0]
C_NORMS = {"robust": [6.1, 5.9, 6.0], "non_robust": [5.1, 4.9, 5.0]}
C_ADVERSARIAL_NORMS = {"robust": [9.1, 8.9, 9.0], "non_robust": [6.1, 5.9, 6.0]}


def group(center, scale=0.01, pattern=SEED):
    return [center + scale * s for s in pattern]


def g_group(center, scale=0.01):
    return group(center, scale, pattern=SEED_G)


def groups(robust, non_robust):
    return {"robust": robust, "non_robust": non_robust}


def topk(p, g, **kwargs):
    return set_c_outcome("topk", p, g, clean_norms=C_NORMS, **kwargs)


# P at the non-robust group's center 2.0 and the robust group's 1.6: normalized, 1.0 and 0.8, so R_P = -0.2. G at 2.0
# and 1.7: R_G = -0.15.
P_LOWER = groups(group(1.6), group(2.0))
G_LOWER = groups(g_group(1.7), g_group(2.0))


def test_set_c_published_signs_are_the_frozen_rules():
    """The TopK error's published sign maps to lower for the robust-data models; the count has none on set (c)."""
    assert SET_C_PUBLISHED_SIGN == {"count": None, "topk": -1}


def test_set_c_normalizes_by_the_non_robust_groups_mean():
    """R_P is the difference of the normalized means, robust minus non-robust: 1.6 / 2.0 - 1 = -0.2. Normalizing by
    all six models' mean (1.8) would give -0.222."""
    result = topk(P_LOWER, G_LOWER)
    assert result.r_p.estimate == pytest.approx(-0.2)
    assert result.r_g.estimate == pytest.approx(-0.15)


def test_set_c_intervals_are_welch_on_the_normalized_values():
    rng = np.random.default_rng(3)
    p = groups(list(1.6 + rng.normal(0, 0.05, 3)), list(2.0 + rng.normal(0, 0.05, 3)))
    g = groups(list(3.4 + rng.normal(0, 0.1, 3)), list(4.0 + rng.normal(0, 0.1, 3)))
    result = topk(p, g)
    p_ref, g_ref = np.mean(p["non_robust"]), np.mean(g["non_robust"])
    p_n = {k: np.array(v) / p_ref for k, v in p.items()}
    g_n = {k: np.array(v) / g_ref for k, v in g.items()}
    assert result.r_p == welch_interval(p_n["robust"], p_n["non_robust"])
    assert result.r_g == welch_interval(g_n["robust"], g_n["non_robust"])
    assert result.delta == welch_interval(p_n["robust"] - g_n["robust"], p_n["non_robust"] - g_n["non_robust"])
    assert result.delta.estimate == pytest.approx(result.r_p.estimate - result.r_g.estimate)


def test_set_c_each_condition_is_normalized_by_its_own_non_robust_mean():
    """Multiplying every G value by a constant changes nothing: the non-robust group's G mean absorbs it."""
    once = topk(P_LOWER, G_LOWER)
    scaled = topk(P_LOWER, groups([7 * v for v in g_group(1.7)], [7 * v for v in g_group(2.0)]))
    assert scaled.r_g.estimate == pytest.approx(once.r_g.estimate)
    assert scaled.outcome == once.outcome


def test_set_c_topk_remains():
    result = topk(P_LOWER, G_LOWER)
    assert result.r_g.side() == -1
    assert result.delta.side() == -1 and result.delta.high - result.delta.low > 0.01  # a real width, not a point
    assert result.outcome == REMAINS
    assert result.share == pytest.approx(0.25)  # Δ / R_P = (-0.2 + 0.15) / -0.2


def test_set_c_topk_changes_under_the_control_when_r_g_is_zero():
    result = topk(P_LOWER, groups(g_group(2.0), g_group(2.0)))
    assert result.r_g.side() == 0
    assert result.delta.side() == -1 and result.delta.high - result.delta.low > 0.01
    assert result.outcome == CHANGES
    assert result.share is None


def test_set_c_topk_changes_under_the_control_when_r_g_lies_on_the_opposite_side():
    result = topk(P_LOWER, groups(g_group(2.2), g_group(2.0)))
    assert result.r_g.side() == 1 and result.delta.side() == -1
    assert result.outcome == CHANGES


@pytest.mark.parametrize("robust_p", [2.0, 2.4])
def test_set_c_topk_not_reproduced_when_robust_is_not_lower(robust_p):
    assert topk(groups(group(robust_p), group(2.0)), G_LOWER).outcome == NOT_REPRODUCED


def test_set_c_topk_inconclusive():
    """G's difference equals P's but its interval is wide; P - G then has a wide interval about zero."""
    result = topk(P_LOWER, groups(group(1.6, scale=0.6), group(2.0, scale=0.6)))
    assert result.r_p.side() == -1 and result.r_g.side() == 0 and result.delta.side() == 0
    assert result.outcome == INCONCLUSIVE


def count(p, g, **kwargs):
    return set_c_outcome("count", p, g, clean_norms=C_NORMS, **kwargs)


def test_set_c_count_reports_its_differences_without_an_outcome():
    result = count(groups(group(2.4), group(2.0)), groups(g_group(2.1), g_group(2.0)),
                   adversarial_norms=C_ADVERSARIAL_NORMS)
    assert result.outcome is None and result.share is None
    assert result.r_p.estimate == pytest.approx(0.2)
    assert result.r_g.estimate == pytest.approx(0.05)
    assert result.delta.estimate == pytest.approx(0.15)


def test_set_c_norm_ratios_are_the_robust_group_over_the_non_robust_group():
    """The clean-input ratio for both measures; the adversarial-input ratio for the count, beside it."""
    result = count(P_LOWER, G_LOWER, adversarial_norms=C_ADVERSARIAL_NORMS)
    assert result.norm_ratio == pytest.approx(6.0 / 5.0)
    assert result.norm_ratio_adversarial == pytest.approx(9.0 / 6.0)
    assert topk(P_LOWER, G_LOWER).norm_ratio == pytest.approx(6.0 / 5.0)
    assert topk(P_LOWER, G_LOWER).norm_ratio_adversarial is None


def test_set_c_refuses_an_adversarial_input_ratio_for_the_topk_error():
    """The rule gives the adversarial-input ratio for the count only; the TopK error is measured on clean inputs."""
    with pytest.raises(ValueError, match="TopK error has no adversarial-input"):
        topk(P_LOWER, G_LOWER, adversarial_norms=C_ADVERSARIAL_NORMS)


def test_set_c_can_reach_the_uncovered_combination_and_raises_on_it():
    """Unlike the paired slope, set (c)'s three Welch intervals have their own degrees of freedom: here R_P (df 4) is
    below zero, R_G (df 4) above it, and Δ (df 2) includes zero, so the rule gives no outcome and says so."""
    non_robust = group(1.0)
    p = groups([0.976 + 0.01 * s for s in SEED], non_robust)
    g = groups([1.024 - 0.01 * s for s in SEED], non_robust)
    with pytest.raises(UncoveredOutcome, match="does not cover"):
        topk(p, g)


def test_set_c_reports_the_models_per_group():
    assert topk(P_LOWER, G_LOWER).models == {"robust": 3, "non_robust": 3}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"measure": "fpd"}, "measure must be one of"),
        ({"p_values": {"robust": group(1.6)}}, "groups"),
        ({"g_values": groups(group(1.7)[:2], group(2.0))}, "not paired by model"),
        ({"clean_norms": groups(C_NORMS["robust"][:2], C_NORMS["non_robust"])}, "one norm per model"),
        ({"measure": "count",
          "adversarial_norms": groups(C_ADVERSARIAL_NORMS["robust"], C_ADVERSARIAL_NORMS["non_robust"][:2])},
         "one norm per model"),
        ({"p_values": groups([1.6], [2.0]), "g_values": groups([1.7], [2.0]), "clean_norms": groups([6.0], [5.0])},
         "at least two values"),
        ({"p_values": groups(group(1.6), [0.0, 0.0, 0.0])}, "must be positive"),
        ({"g_values": groups([float("nan")] + group(1.7)[1:], group(2.0))}, "not finite"),
    ],
)
def test_set_c_refuses_malformed_input(change, reason):
    arguments = {"measure": "topk", "p_values": P_LOWER, "g_values": G_LOWER, "clean_norms": C_NORMS, **change}
    with pytest.raises(ValueError, match=reason):
        set_c_outcome(**arguments)
