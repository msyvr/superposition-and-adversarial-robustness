"""Week 4 C3, the calibration: how much of set (b)'s count change could scale alone produce?

Lives at src/iuha/calibration.py. From docs/prereg.md ("Calibration, week 4") and week 4's C3:

  Ratio       The ratio of mean activation norms, epsilon = 0.03 models over epsilon = 0 models, at layer4.1,
              clean inputs.
  Prediction  Read that ratio on P5's curve, interpolated in log c, to predict the change in the clean-input count
              that scale alone produces. If the ratio lies outside P5's grid, P5 is rerun at it.
  Rule        If the predicted change is less than half the observed change (a convention), scale accounts at
              most for the sign of the published result.

P5's curve is its mean count at each c (lambda = 0.1). The predicted change is the curve at the ratio minus the
curve at c = 1, in count units; the relative change, curve(ratio) / curve(1) - 1, is reported beside it. The
observed change is the epsilon = 0.03 models' mean clean-input count minus the epsilon = 0 models'.
"""
from __future__ import annotations

import csv
import itertools
import math
from pathlib import Path

VERSION = "calibration.py 2026-11-03 v1"
HALF = 0.5                         # the rule's convention


def norm_ratio(norms_eps003, norms_eps0) -> float:
    """Mean of the epsilon = 0.03 models' mean activation norms over the epsilon = 0 models'."""
    a, b = list(norms_eps003), list(norms_eps0)
    if not a or not b:
        raise ValueError("need at least one model on each side")
    if min(a + b) <= 0:
        raise ValueError("mean activation norms must be positive")
    return (sum(a) / len(a)) / (sum(b) / len(b))


def curve_at(curve: dict, c: float) -> float:
    """P5's curve {c: mean count} at c, linear in log c between grid points. Raises outside the grid."""
    if c <= 0:
        raise ValueError(f"c must be positive, got {c}")
    xs = sorted(curve)
    if len(xs) < 2:
        raise ValueError("P5's curve needs at least two scales")
    if c < xs[0] or c > xs[-1]:
        raise ValueError(f"c = {c:g} lies outside P5's grid [{xs[0]:g}, {xs[-1]:g}]: rerun P5 at it")
    lc = math.log(c)
    for lo, hi in itertools.pairwise(xs):
        if lo <= c <= hi:
            t = (lc - math.log(lo)) / (math.log(hi) - math.log(lo))
            return curve[lo] + t * (curve[hi] - curve[lo])
    raise AssertionError("unreachable")


def predicted_change(curve: dict, ratio: float) -> dict:
    """The count change scale alone produces: curve(ratio) - curve(1), and its relative form."""
    if 1.0 not in curve:
        raise ValueError("P5's curve must include c = 1, the unscaled point")
    xs = sorted(curve)
    inside = xs[0] <= ratio <= xs[-1]
    out = {"ratio": ratio, "grid": xs, "inside_grid": inside, "curve_at_1": curve[1.0]}
    if not inside:
        out.update(predicted_count=None, predicted_change=None, predicted_relative_change=None,
                   action=f"the ratio {ratio:g} lies outside P5's grid [{xs[0]:g}, {xs[-1]:g}]: rerun P5 at it")
        return out
    at = curve_at(curve, ratio)
    out.update(predicted_count=at, predicted_change=at - curve[1.0], predicted_relative_change=at / curve[1.0] - 1,
               action=None)
    return out


def apply_rule(predicted: float, observed: float) -> dict:
    """The rule: scale accounts at most for the sign if the predicted change is less than half the observed.

    With both changes in count units and the observed change nonzero, the fraction predicted / observed is
    compared with one half; a predicted change of the opposite sign gives a negative fraction, below one half.
    """
    if observed == 0:
        raise ValueError("the observed change is zero: the rule's fraction is undefined")
    fraction = predicted / observed
    sign_only = fraction < HALF
    return {
        "predicted_change": predicted, "observed_change": observed, "fraction": fraction, "threshold": HALF,
        "scale_accounts_at_most_for_sign": sign_only,
        "conclusion": ("scale accounts at most for the sign of the published result; the paper says so"
                       if sign_only else "scale can account for the size of the published rise; the paper says so"),
    }


def read_p5_curve(p5_counts_csv) -> dict:
    """P5's curve {c: mean count} from p5_counts.csv (the rows with kind = scale, lambda = 0.1)."""
    curve = {}
    with Path(p5_counts_csv).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["kind"] == "scale" and math.isclose(float(row["lambda"]), 0.1):
                curve[float(row["c"])] = float(row["mean"])
    if not curve:
        raise ValueError(f"no scale rows at lambda = 0.1 in {p5_counts_csv}")
    return curve


def calibrate(curve: dict, norms_eps003, norms_eps0, counts_eps003, counts_eps0) -> dict:
    """The whole calibration from P5's curve and the models' clean-input norms and counts at layer4.1."""
    ratio = norm_ratio(norms_eps003, norms_eps0)
    pred = predicted_change(curve, ratio)
    observed = sum(counts_eps003) / len(counts_eps003) - sum(counts_eps0) / len(counts_eps0)
    result = {"ratio": ratio, "prediction": pred, "observed_change": observed, "version": VERSION}
    if pred["inside_grid"]:
        result["rule"] = apply_rule(pred["predicted_change"], observed)
    return result