"""X3's registered rule for each expected reading (docs/prereg.md, "December 5, 2026: X3's expected readings").

Lives at src/iuha/x3_readings.py. Each change is an input's value minus x-hat's, in the same measure, condition and
autoencoder seed. With two seeds no interval is computed:

  direction   "met" if the change has the expected sign at both seeds, "not met" if the opposite sign at both,
              "mixed" otherwise (a zero change has no sign).
  unchanged   "met" if the change is within 5 percent of x-hat's value at both seeds, otherwise "not met".
  identity    "met" if the doubled set's raw count is within 5 percent of x-hat's raw count at lambda = 0.05 at both
              seeds (the scale-penalty identity, P5), otherwise "not met".

The pipeline check comes first: the source's raw count at seed 1001 within 5 percent of P5's stored value.
"""
from __future__ import annotations

VERSION = "x3_readings.py 2026-12-05 v1"
TOLERANCE = 0.05                       # P5's convention
CONDITIONS = ("raw", "rescale", "standardize")
SIGN = {"rises": 1, "falls": -1}

EXPECTED = {
    ("double", "count", "raw"): "rises",
    **{("double", "count", c): "unchanged" for c in ("rescale", "standardize")},
    **{("double", "topk", c): "unchanged" for c in CONDITIONS},
    **{(name, measure, c): "falls" for name in ("tight_frame", "drop") for measure in ("count", "topk")
       for c in CONDITIONS},
}


def changes(values: dict, baseline: dict) -> dict:
    """{seed: value - baseline} for the same seeds."""
    if set(values) != set(baseline):
        raise ValueError(f"seeds differ: {sorted(values)} against {sorted(baseline)}")
    return {seed: values[seed] - baseline[seed] for seed in sorted(values)}


def _two_seeds(d: dict) -> None:
    if len(d) != 2:
        raise ValueError(f"the rule is registered for two seeds, got {len(d)}")


def direction(change: dict, expected: str) -> str:
    """The registered direction rule over the seeds' changes."""
    if expected not in SIGN:
        raise ValueError(f"no direction rule for {expected!r}")
    _two_seeds(change)
    signs = {(v > 0) - (v < 0) for v in change.values()}
    if signs == {SIGN[expected]}:
        return "met"
    if signs == {-SIGN[expected]}:
        return "not met"
    return "mixed"


def unchanged(change: dict, baseline: dict) -> str:
    """Within 5 percent of x-hat's value at every seed."""
    _two_seeds(change)
    ok = all(abs(change[s]) <= TOLERANCE * abs(baseline[s]) for s in change)
    return "met" if ok else "not met"


def identity(doubled: dict, half_penalty: dict) -> str:
    """The doubled set's raw count against x-hat's raw count at half the penalty, within 5 percent at every seed."""
    _two_seeds(doubled)
    ok = all(abs(doubled[s] - half_penalty[s]) <= TOLERANCE * abs(half_penalty[s]) for s in changes(doubled, half_penalty))
    return "met" if ok else "not met"


def pipeline_check(source_count: float, p5_count: float) -> dict:
    """The source's raw count at the check seed against P5's stored value for that seed."""
    rel = (source_count - p5_count) / p5_count
    return {"source_count": source_count, "p5_count": p5_count, "relative_difference": rel,
            "met": abs(rel) <= TOLERANCE}


def classify(name: str, measure: str, condition: str, values: dict, baseline: dict) -> dict:
    """One registered expectation applied to one input, measure and condition."""
    expected = EXPECTED[(name, measure, condition)]
    delta = changes(values, baseline)
    verdict = unchanged(delta, baseline) if expected == "unchanged" else direction(delta, expected)
    return {"input": name, "measure": measure, "condition": condition, "expected": expected,
            "values": values, "baseline": baseline, "changes": delta, "reading": verdict}
