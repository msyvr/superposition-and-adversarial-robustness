"""The decision rule (the proposal's Methods, "The decision rule, per measure"; week 2, task B5).

Written by team iuha. Turns every number the paper reports into an outcome by the rule docs/prereg.md copies from the
proposal, so it is written and tested before any outcome exists. One function per kind of measure:

- activation_outcome: the count and the TopK error on a model set, from per-model values in the authors' condition (P)
  and under the global rescale (G), with the clean-input norm ratio and, for the count, the adversarial-input one;
- set_c_outcome: the same two measures on set (c), which has no ε: robust-data against non-robust-data models
  (week 4, task B5);
- weight_measure_outcome: FPD or squared-dot interference in the toy, against the weight-penalty arm;
- toy_count_differences: the count in the toy, which has no published sign there, so no outcome.

Intervals are 95 percent t intervals: from the least-squares slope on ε for activation measures (degrees of freedom:
models minus two), and Welch's across seeds for set (c)'s groups and across restarts for the toy's arms. The
classifications are separate functions of the intervals alone (classify_activation, classify_weight), so each outcome
can be checked without data.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

LEVEL = 0.95

NOT_REPRODUCED = "not reproduced"
CHANGES = "changes under the control"
REMAINS = "remains"
INCONCLUSIVE = "inconclusive"
SCALE_ARTIFACT = "scale artifact"

# The published signs (the proposal's decision rule): the count rises with ε at the deepest stage of set (b) (Bereska
# et al.); the TopK error falls with ε (Gorton and Lewis). The toy's weight measures are reproduced when the
# adversarial arm's value is lower than the standard arm's, so classify_weight takes no sign.
PUBLISHED_SIGN = {"count": 1, "topk": -1}

# Set (c) (docs/prereg.md, the decision rule): the TopK error's published sign maps to lower for the robust-data
# models; the count has no published sign on set (c), so its differences are reported without an outcome.
SET_C_PUBLISHED_SIGN = {"count": None, "topk": -1}
SET_C_GROUPS = ("robust", "non_robust")

TOY_ARMS = ("standard", "adversarial", "penalty")
TOY_COUNT_ARMS = ("standard", "adversarial")
TOY_CONDITIONS = ("raw", "rescale", "standardize")


class UncoveredOutcome(ValueError):
    """R_P reproduced, R_G's interval on the side opposite the published sign, and Δ's interval including zero: the one
    combination the four outcomes do not cover. With Δ the paired slope (sets (a) and (b)) it cannot arise from data,
    since Δ's half-width is at most the sum of R_P's and R_G's. On set (c) it can: each of the three Welch intervals
    has its own degrees of freedom, so Δ's can be the widest. It is raised, not assumed away."""


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    df: float

    def side(self) -> int:
        """1 if the interval lies above zero, -1 if below, 0 if it includes zero (an end at zero includes it). An end
        that is not a number raises, since it would otherwise read silently as including zero."""
        if math.isnan(self.low) or math.isnan(self.high):
            raise ValueError(f"an end of {self} is not a number, so its side is undefined")
        if self.low > 0:
            return 1
        if self.high < 0:
            return -1
        return 0


@dataclass(frozen=True)
class ActivationResult:
    r_p: Interval
    r_g: Interval
    delta: Interval
    norm_ratio: float
    outcome: str
    share: float | None  # Δ / R_P, reported beside "remains"; None for the other outcomes
    models: int
    norm_ratio_adversarial: float | None = None  # the count's, from adversarial-input norms; None if none were given


@dataclass(frozen=True)
class SetCResult:
    r_p: Interval  # robust minus non-robust, each model's P value normalized by the non-robust group's mean
    r_g: Interval  # the same under the global rescale
    delta: Interval  # the per-model P - G, robust minus non-robust
    norm_ratio: float  # the robust group's mean clean-input activation norm over the non-robust group's
    norm_ratio_adversarial: float | None  # the same from adversarial-input norms; None if none were given
    outcome: str | None  # None for the count, which has no published sign on set (c)
    share: float | None  # Δ / R_P, reported beside "remains"; None otherwise
    models: dict  # group -> number of models


@dataclass(frozen=True)
class WeightResult:
    reproduction: Interval  # the measure itself, adversarial minus standard
    vulnerability_adv_minus_pen: Interval
    vulnerability_pen_minus_std: Interval
    fixed_energy_adv_minus_pen: Interval
    fixed_energy_pen_minus_std: Interval
    stored_count_adv_minus_pen: Interval
    outcome: str


@dataclass(frozen=True)
class ToyCountResult:
    count_adv_minus_std: dict  # input condition -> Interval
    stored_count_adv_minus_std: Interval
    fixed_energy_adv_minus_std: Interval
    delta_adv_minus_std: Interval  # Δ per model is the raw count minus the globally rescaled count


def _finite(values, name) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} has a value that is not finite")
    return array


def _t_quantile(df) -> float:
    return float(stats.t.ppf(0.5 + LEVEL / 2, df))


def _check_sign(published_sign) -> None:
    if published_sign not in (1, -1):
        raise ValueError(f"published_sign must be 1 or -1, got {published_sign!r}")


def _check_keys(mapping, expected, what, name) -> None:
    if set(mapping) != set(expected):
        raise ValueError(f"{name} must have the {what} {sorted(expected)}, got {sorted(mapping)}")


# --- the building blocks ---------------------------------------------------------------------------------------------


def slope_interval(x, y) -> Interval:
    """The least-squares slope of y on x, with its 95 percent t interval on len(x) - 2 degrees of freedom. The
    standard error is sqrt(SSR / df / Sxx), from the residuals, as scipy.stats.linregress computes it but without its
    rounding on a near-perfect fit."""
    x, y = _finite(x, "x"), _finite(y, "y")
    if x.size != y.size:
        raise ValueError(f"{x.size} x values against {y.size} y values")
    if x.size < 3:
        raise ValueError("a slope's interval needs at least three points")
    if np.ptp(x) == 0:
        raise ValueError("x never varies, so no slope is defined")
    dx = x - x.mean()
    sxx = float(dx @ dx)
    slope = float(dx @ (y - y.mean()) / sxx)
    residuals = y - y.mean() - slope * dx
    df = x.size - 2
    half = _t_quantile(df) * math.sqrt(float(residuals @ residuals) / df / sxx)
    return Interval(slope, slope - half, slope + half, df)


def welch_interval(a, b) -> Interval:
    """mean(a) - mean(b), with Welch's 95 percent t interval (unequal variances, Welch-Satterthwaite degrees of
    freedom). If both sides are constant the difference is known exactly: the interval is that one point, with no
    degrees of freedom (a readout reported beside an outcome, such as a stored count, can be constant)."""
    a, b = _finite(a, "a"), _finite(b, "b")
    if a.size < 2 or b.size < 2:
        raise ValueError("Welch's interval needs at least two values on each side")
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    difference = float(a.mean() - b.mean())
    if va + vb == 0:
        return Interval(difference, difference, difference, math.nan)
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    half = _t_quantile(df) * math.sqrt(va + vb)
    return Interval(difference, difference - half, difference + half, float(df))


def normalize(values, epsilons) -> tuple[float, ...]:
    """Each model's value divided by the mean over the epsilon = 0 models: Bereska et al.'s normalization, and the form
    in which the response, the resolution (task C4), and every slope here read a measure."""
    values, eps = _finite(values, "values"), _finite(epsilons, "epsilons")
    if values.size != eps.size:
        raise ValueError(f"{values.size} values against {eps.size} epsilons")
    reference = values[eps == 0]
    if reference.size == 0:
        raise ValueError("no epsilon = 0 model to normalize by")
    mean = reference.mean()
    if not mean > 0:
        raise ValueError(f"the epsilon = 0 models' mean must be positive, got {mean}")
    return tuple(float(v) for v in values / mean)


def norm_ratio(clean_norms, epsilons) -> float:
    """The mean activation norm of the largest-epsilon models over that of the epsilon = 0 models."""
    norms, eps = _finite(clean_norms, "clean_norms"), _finite(epsilons, "epsilons")
    if norms.size != eps.size:
        raise ValueError(f"{norms.size} norms against {eps.size} epsilons")
    reference = norms[eps == 0]
    if reference.size == 0 or not reference.mean() > 0:
        raise ValueError("the epsilon = 0 models' mean norm must exist and be positive")
    return float(norms[eps == eps.max()].mean() / reference.mean())


# --- activation measures --------------------------------------------------------------------------------------------


def classify_activation(r_p: Interval, r_g: Interval, delta: Interval, published_sign: int) -> str:
    """The outcome of an activation measure from its three intervals, by the proposal's four outcomes. Raises
    UncoveredOutcome on the one combination they do not cover."""
    _check_sign(published_sign)
    if r_p.side() != published_sign:
        return NOT_REPRODUCED
    if r_g.side() == published_sign:
        return REMAINS
    if delta.side() != 0:
        return CHANGES
    if r_g.side() == 0:
        return INCONCLUSIVE
    raise UncoveredOutcome(
        f"R_P {r_p} reproduces the published sign {published_sign:+d}, R_G {r_g} lies on the opposite side, and "
        f"Δ {delta} includes zero: the rule does not cover this. Post the values; the track owner decides, posts the "
        "reason, and the paper states it."
    )


def activation_outcome(p_values, g_values, epsilons, published_sign, clean_norms,
                       adversarial_norms=None) -> ActivationResult:
    """An activation measure on one model set at one stage. p_values and g_values are each model's value in the
    authors' condition and under the global rescale; each is normalized by its own epsilon = 0 mean. R_P and R_G are
    their slopes on epsilon, Δ the slope of the per-model difference (so the comparison is paired by model), and
    norm_ratio the clean-input mean activation norm of the largest-epsilon models over the epsilon = 0 models'. For the
    count, adversarial_norms gives the same ratio on adversarial inputs, reported beside it."""
    _check_sign(published_sign)
    eps = _finite(epsilons, "epsilons")
    p, g = np.array(normalize(p_values, eps)), np.array(normalize(g_values, eps))
    ratio = norm_ratio(clean_norms, eps)
    ratio_adversarial = None if adversarial_norms is None else norm_ratio(adversarial_norms, eps)
    r_p, r_g, delta = slope_interval(eps, p), slope_interval(eps, g), slope_interval(eps, p - g)
    outcome = classify_activation(r_p, r_g, delta, published_sign)
    share = delta.estimate / r_p.estimate if outcome == REMAINS else None
    return ActivationResult(r_p, r_g, delta, ratio, outcome, share, int(eps.size), ratio_adversarial)


# --- set (c): robust against non-robust training data ---------------------------------------------------------------


def _set_c_groups(values, name) -> dict[str, np.ndarray]:
    _check_keys(values, SET_C_GROUPS, "groups", name)
    return {group: _finite(values[group], f"{name}[{group!r}]") for group in SET_C_GROUPS}


def _over_non_robust_mean(values: dict, name) -> dict[str, np.ndarray]:
    """Every model's value divided by the non-robust group's mean: set (c)'s normalization, in place of ε = 0's."""
    mean = values["non_robust"].mean()
    if not mean > 0:
        raise ValueError(f"the non-robust group's mean {name} must be positive, got {mean}")
    return {group: v / mean for group, v in values.items()}


def _group_norm_ratio(norms, name, sizes) -> float:
    """The robust group's mean activation norm over the non-robust group's."""
    norms = _set_c_groups(norms, name)
    if {group: v.size for group, v in norms.items()} != sizes:
        raise ValueError(f"{name} must have one norm per model in each group, {sizes}")
    return float(_over_non_robust_mean(norms, name)["robust"].mean())


def set_c_outcome(measure, p_values, g_values, clean_norms, adversarial_norms=None) -> SetCResult:
    """The count or the TopK error on set (c), which has no ε (docs/prereg.md, the decision rule). Each argument maps
    each group ("robust", "non_robust") to its per-model values, in the same model order. P and G are each normalized
    by the non-robust group's mean; R_P and R_G are the robust-minus-non-robust differences of the normalized values,
    and Δ that of the per-model P - G, each with Welch's interval across the seeds. The TopK error is classified with
    its published sign mapped to lower for the robust-data models, and can raise UncoveredOutcome (post the values,
    as the rule says); the count is reported without an outcome. adversarial_norms is the count's alone: the TopK
    error is measured on clean inputs, so it has no adversarial-input ratio."""
    if measure not in SET_C_PUBLISHED_SIGN:
        raise ValueError(f"measure must be one of {sorted(SET_C_PUBLISHED_SIGN)}, got {measure!r}")
    if measure == "topk" and adversarial_norms is not None:
        raise ValueError("the TopK error has no adversarial-input norm ratio; adversarial_norms is the count's")
    p, g = _set_c_groups(p_values, "p_values"), _set_c_groups(g_values, "g_values")
    sizes = {group: int(p[group].size) for group in SET_C_GROUPS}
    g_sizes = {group: int(g[group].size) for group in SET_C_GROUPS}
    if g_sizes != sizes:
        raise ValueError(f"the P and G values are not paired by model: {sizes} P values against {g_sizes} G values")
    p, g = _over_non_robust_mean(p, "P value"), _over_non_robust_mean(g, "G value")
    r_p = welch_interval(p["robust"], p["non_robust"])
    r_g = welch_interval(g["robust"], g["non_robust"])
    delta = welch_interval(p["robust"] - g["robust"], p["non_robust"] - g["non_robust"])
    sign = SET_C_PUBLISHED_SIGN[measure]
    outcome = None if sign is None else classify_activation(r_p, r_g, delta, sign)
    return SetCResult(
        r_p=r_p, r_g=r_g, delta=delta,
        norm_ratio=_group_norm_ratio(clean_norms, "clean_norms", sizes),
        norm_ratio_adversarial=(None if adversarial_norms is None
                                else _group_norm_ratio(adversarial_norms, "adversarial_norms", sizes)),
        outcome=outcome,
        share=delta.estimate / r_p.estimate if outcome == REMAINS else None,
        models=sizes,
    )


# --- the toy's weight measures --------------------------------------------------------------------------------------


def classify_weight(reproduction: Interval, vulnerability_adv_minus_pen: Interval,
                    vulnerability_pen_minus_std: Interval) -> str:
    """The outcome of a toy weight measure from its reproduction test and the two vulnerability differences. Lower
    vulnerability is the negative side. Scale artifact takes an adversarial-minus-penalty interval that includes zero
    or lies above it, as docs/prereg.md words it."""
    if reproduction.side() != -1:
        return NOT_REPRODUCED
    if vulnerability_adv_minus_pen.side() == -1:
        return REMAINS
    if vulnerability_pen_minus_std.side() == -1:
        return SCALE_ARTIFACT
    return INCONCLUSIVE


def weight_measure_outcome(measure, vulnerability, fixed_energy, stored_count) -> WeightResult:
    """One toy weight measure (FPD or squared-dot interference), judged on its own. Each argument maps each arm
    ("standard", "adversarial", "penalty") to its per-restart values, each already averaged over the superposition
    range less the sparsities the tuning excludes, the same set for every arm."""
    for name, arms in (("measure", measure), ("vulnerability", vulnerability), ("fixed_energy", fixed_energy),
                       ("stored_count", stored_count)):
        _check_keys(arms, TOY_ARMS, "arms", name)
    reproduction = welch_interval(measure["adversarial"], measure["standard"])
    adv_pen = welch_interval(vulnerability["adversarial"], vulnerability["penalty"])
    pen_std = welch_interval(vulnerability["penalty"], vulnerability["standard"])
    return WeightResult(
        reproduction=reproduction,
        vulnerability_adv_minus_pen=adv_pen,
        vulnerability_pen_minus_std=pen_std,
        fixed_energy_adv_minus_pen=welch_interval(fixed_energy["adversarial"], fixed_energy["penalty"]),
        fixed_energy_pen_minus_std=welch_interval(fixed_energy["penalty"], fixed_energy["standard"]),
        stored_count_adv_minus_pen=welch_interval(stored_count["adversarial"], stored_count["penalty"]),
        outcome=classify_weight(reproduction, adv_pen, pen_std),
    )


# --- the toy's count ------------------------------------------------------------------------------------------------


def toy_count_differences(counts, stored_count, fixed_energy) -> ToyCountResult:
    """The count in the toy, read against the stored count. counts maps each arm ("standard", "adversarial") to each
    input condition's per-restart counts; stored_count and fixed_energy map each arm to per-restart values. Δ per
    model is the raw count minus the globally rescaled count (paired by model), compared between the arms."""
    _check_keys(counts, TOY_COUNT_ARMS, "arms", "counts")
    _check_keys(stored_count, TOY_COUNT_ARMS, "arms", "stored_count")
    _check_keys(fixed_energy, TOY_COUNT_ARMS, "arms", "fixed_energy")
    for arm in TOY_COUNT_ARMS:
        _check_keys(counts[arm], TOY_CONDITIONS, "conditions", f"counts[{arm!r}]")
    deltas = {}
    for arm in TOY_COUNT_ARMS:
        raw, rescale = _finite(counts[arm]["raw"], "raw"), _finite(counts[arm]["rescale"], "rescale")
        if raw.size != rescale.size:
            raise ValueError(f"the {arm} arm's raw and rescaled counts are not paired by model")
        deltas[arm] = raw - rescale
    return ToyCountResult(
        count_adv_minus_std={c: welch_interval(counts["adversarial"][c], counts["standard"][c])
                             for c in TOY_CONDITIONS},
        stored_count_adv_minus_std=welch_interval(stored_count["adversarial"], stored_count["standard"]),
        fixed_energy_adv_minus_std=welch_interval(fixed_energy["adversarial"], fixed_energy["standard"]),
        delta_adv_minus_std=welch_interval(deltas["adversarial"], deltas["standard"]),
    )
