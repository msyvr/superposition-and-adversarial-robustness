"""iuha.toy.outcomes: the toy's outcomes from every model's readouts, by decision.py (week 3, B9)."""

import math

import pytest

from iuha.decision import INCONCLUSIVE, NOT_REPRODUCED, REMAINS, SCALE_ARTIFACT
from iuha.toy.outcomes import (
    count_outcome,
    kept_sparsities,
    restart_means,
    weight_outcomes,
)

NOISE = [0.0, 0.01, -0.01, 0.02, -0.02, 0.005, -0.005, 0.015, -0.015, 0.0]  # ten restarts


def rows_for(arm, values, sparsities=(0, 1, 2)):
    """One row per sparsity and restart: each readout at its arm's value plus the restart's noise, the same at
    every sparsity, so a restart's mean over sparsities is its value."""
    rows = []
    for k in sparsities:
        for r, n in enumerate(NOISE, start=1):
            rows.append({"arm": arm, "sparsity_index": k, "restart": r, **{name: v + n for name, v in values.items()}})
    return rows


BASE = {"fixed_energy_interference": 0.5, "stored_count": 90.0, "count_raw": 30.0, "count_rescale": 30.0,
        "count_standardize": 40.0}


def arms(fpd, vulnerability, interference=None):
    interference = interference or fpd
    return {arm: rows_for(arm, {**BASE, "fpd": fpd[i], "interference": interference[i],
                                "vulnerability": vulnerability[i]})
            for i, arm in enumerate(("standard", "adversarial", "penalty"))}


def test_kept_sparsities_are_the_superposition_range_less_the_excluded():
    assert kept_sparsities([4, 5, 6, 7], kept=[0, 1, 2, 3, 4, 6, 7]) == [4, 6, 7]


def test_kept_sparsities_refuse_an_empty_set():
    with pytest.raises(ValueError, match="no sparsity"):
        kept_sparsities([4, 5], kept=[0, 1])


def test_restart_means_average_each_restart_over_the_kept_sparsities_only():
    rows = [{"sparsity_index": k, "restart": r, "fpd": 10 * k + r} for k in (0, 1, 2) for r in (1, 2)]
    assert restart_means(rows, [1, 2], "fpd") == [16.0, 17.0]  # (11 + 21) / 2, (12 + 22) / 2


def test_restart_means_refuse_a_missing_or_not_finite_value():
    rows = [{"sparsity_index": 1, "restart": 1, "fpd": 1.0}, {"sparsity_index": 2, "restart": 1, "fpd": math.nan}]
    with pytest.raises(ValueError, match="finite"):
        restart_means(rows, [1, 2], "fpd")
    with pytest.raises(ValueError, match=r"restart 1 lacks fpd at S indices \[2\]"):
        restart_means([*rows[:1], {"sparsity_index": 2, "restart": 2, "fpd": 1.0}], [1, 2], "fpd")


@pytest.mark.parametrize("vulnerability, outcome", [
    ((1.3, 1.1, 1.1), SCALE_ARTIFACT),   # the penalty arm, at the adversarial arm's FPD, is as robust
    ((1.3, 0.9, 1.1), REMAINS),          # adversarial training gains more than matching the norm
    ((1.3, 1.3, 1.3), INCONCLUSIVE),     # no arm gains
])
def test_weight_outcomes_by_the_registered_rule(vulnerability, outcome):
    results = weight_outcomes(arms((5.0, 4.0, 4.0), vulnerability), kept=[1, 2])
    assert results["fpd"].outcome == outcome
    assert results["interference"].outcome == outcome


def test_each_weight_measure_has_its_own_reproduction_test():
    results = weight_outcomes(arms((5.0, 4.0, 4.0), (1.3, 1.1, 1.1), interference=(0.1, 0.2, 0.2)), kept=[1, 2])
    assert results["fpd"].outcome == SCALE_ARTIFACT
    assert results["interference"].outcome == NOT_REPRODUCED


def test_count_outcome_reads_the_adversarial_minus_standard_differences():
    rows = arms((5.0, 4.0, 4.0), (1.3, 1.1, 1.1))
    rows["adversarial"] = [{**r, "count_raw": r["count_raw"] - 5, "stored_count": r["stored_count"] - 8}
                           for r in rows["adversarial"]]
    result = count_outcome(rows, kept=[1, 2])
    assert result.count_adv_minus_std["raw"].estimate == pytest.approx(-5.0)
    assert result.count_adv_minus_std["standardize"].estimate == pytest.approx(0.0, abs=1e-12)
    assert result.stored_count_adv_minus_std.estimate == pytest.approx(-8.0)
    assert result.delta_adv_minus_std.estimate == pytest.approx(-5.0)  # raw minus rescale, adversarial against standard
