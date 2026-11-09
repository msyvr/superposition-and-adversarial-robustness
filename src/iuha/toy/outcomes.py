"""The toy's outcomes from every model's readouts, by decision.py (week 3, task B9).

Written by team iuha. docs/prereg.md, "Weight measures in the toy" and "The count in the toy": differences between
arms are computed on restart values averaged over the superposition range, less any sparsities the tuning excludes
(the same set for every arm), with Welch t intervals across the ten restarts. FPD and squared-dot interference are
each judged on their own, with their own reproduction test; the count, which has no published sign in the toy, is read
against the stored count with no outcome.
"""

import math
import statistics

from iuha.decision import (
    TOY_ARMS,
    TOY_CONDITIONS,
    TOY_COUNT_ARMS,
    toy_count_differences,
    weight_measure_outcome,
)

WEIGHT_MEASURES = ("fpd", "interference")


def kept_sparsities(superposition_indices, kept):
    """The superposition range less the sparsities B7's inclusion excludes, in grid order."""
    indices = sorted(set(superposition_indices) & set(kept))
    if not indices:
        raise ValueError("no sparsity is both in the superposition range and kept by the inclusion check")
    return indices


def restart_means(rows, kept, name):
    """Each restart's mean of the readout over the kept sparsities, in restart order. Every restart must have every
    kept sparsity, with a finite value."""
    by_restart = {}
    for row in rows:
        if row["sparsity_index"] in kept:
            value = row[name]
            if value is None or not math.isfinite(value):
                raise ValueError(f"{name} is not finite at S index {row['sparsity_index']}, restart {row['restart']}")
            by_restart.setdefault(row["restart"], {})[row["sparsity_index"]] = value
    for restart, values in by_restart.items():
        if sorted(values) != sorted(kept):
            raise ValueError(f"restart {restart} lacks {name} at S indices {sorted(set(kept) - set(values))}")
    return [statistics.fmean(by_restart[r].values()) for r in sorted(by_restart)]


def _by_arm(rows_by_arm, arms, kept, name):
    return {arm: restart_means(rows_by_arm[arm], kept, name) for arm in arms}


def weight_outcomes(rows_by_arm, kept):
    """FPD's and squared-dot interference's outcomes, each with its reproduction test and the vulnerability,
    fixed-energy interference and stored-count differences beside it."""
    vulnerability = _by_arm(rows_by_arm, TOY_ARMS, kept, "vulnerability")
    fixed_energy = _by_arm(rows_by_arm, TOY_ARMS, kept, "fixed_energy_interference")
    stored_count = _by_arm(rows_by_arm, TOY_ARMS, kept, "stored_count")
    return {measure: weight_measure_outcome(_by_arm(rows_by_arm, TOY_ARMS, kept, measure), vulnerability,
                                            fixed_energy, stored_count)
            for measure in WEIGHT_MEASURES}


def count_outcome(rows_by_arm, kept):
    """The count against the stored count: adversarial minus standard in each condition, beside the stored count's
    and fixed-energy interference's, and Δ between the raw and globally rescaled counts."""
    counts = {arm: {c: restart_means(rows_by_arm[arm], kept, f"count_{c}") for c in TOY_CONDITIONS}
              for arm in TOY_COUNT_ARMS}
    return toy_count_differences(counts, _by_arm(rows_by_arm, TOY_COUNT_ARMS, kept, "stored_count"),
                                 _by_arm(rows_by_arm, TOY_COUNT_ARMS, kept, "fixed_energy_interference"))
