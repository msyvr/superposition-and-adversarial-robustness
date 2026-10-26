"""P4 and the superposition range (week 2, task B2), each against values built by hand."""

import hashlib
import math

import numpy as np
import pytest

from iuha.config import load
from iuha.toy.p4 import (
    DIFFERS,
    OUTCOMES,
    PASS,
    PASS_WITH_GAPS,
    UNCOVERED,
    CheckSettings,
    gaps,
    interpolate_in_log_density,
    load_reference,
    p4_outcome,
    range_after_p4,
    superposition_range,
)


@pytest.fixture
def checks():
    return CheckSettings.from_config(load()["toy_checks"])


def test_config_holds_the_research_docs_conventions(checks):
    assert (checks.p4_pass_gap, checks.p4_gap_limit, checks.superposition_fpd) == (0.10, 0.20, 1.1)
    assert "89d6c1d19c0ade0dfbdcae4a62c661b8570d40ba" in checks.p4_reference  # pinned to a commit
    assert len(checks.p4_reference_sha256) == 64


@pytest.mark.parametrize(
    "change",
    [
        {"p4_pass_gap": 0.0},
        {"p4_gap_limit": 0.05},  # below the pass gap
        {"superposition_fpd": -1.0},
        {"p4_reference_sha256": "abc"},
        {"p4_reference": "http://example.com/metrics.npz"},
        {"unexpected": 1},
    ],
)
def test_check_settings_reject_bad_values(change):
    with pytest.raises(ValueError):
        CheckSettings.from_config({**load()["toy_checks"], **change})


def test_interpolation_is_exact_at_grid_points():
    grid, values = [0.0, 0.5, 0.9], [1.0, 2.0, 5.0]
    assert interpolate_in_log_density(grid, values, [0.0, 0.5, 0.9]) == pytest.approx([1.0, 2.0, 5.0])


def test_interpolation_is_linear_in_log_one_minus_sparsity():
    # Halfway between densities 1 and 0.25 in log density is density 0.5, so S = 0.5 sits halfway.
    assert interpolate_in_log_density([0.0, 0.75], [1.0, 3.0], [0.5]) == pytest.approx([2.0])
    # Halfway in S is not halfway in log density: S = 0.375 (density 0.625) is a third of the way.
    third = math.log(0.625) / math.log(0.25)
    assert interpolate_in_log_density([0.0, 0.75], [1.0, 3.0], [0.375]) == pytest.approx([1.0 + 2.0 * third])


def test_interpolation_does_not_extrapolate_on_either_side():
    above, inside, below = interpolate_in_log_density([0.1, 0.9], [1.0, 5.0], [0.95, 0.5, 0.05])
    assert above is None and below is None
    assert inside is not None


def test_gaps_are_relative_to_the_reference():
    assert gaps([1.1, 0.9], [1.0, 1.0]) == pytest.approx([0.1, -0.1])


@pytest.mark.parametrize(
    "values, expected",
    [
        ([0.05, -0.09, 0.0], "pass"),
        ([0.15, -0.05, 0.12], "pass with gaps recorded"),
        ([0.25, -0.05], "the code differs from the proposal's toy"),
        ([-0.21, 0.01], "the code differs from the proposal's toy"),
        ([0.12, 0.15, 0.11], "the code differs from the proposal's toy"),  # every one off the same way by > 10%
        ([0.05, 0.15], "not covered by the rule"),  # one sign, one gap over 10%, none over 20%
        ([0.10, -0.10], "pass"),  # within 10 percent includes 10
        ([0.20, -0.05], "pass with gaps recorded"),  # within 20 percent includes 20
        ([0.2001, -0.05], "the code differs from the proposal's toy"),
        ([-0.12, -0.15], "the code differs from the proposal's toy"),  # every one off downward by > 10%
        ([0.10, 0.15], "not covered by the rule"),  # 10 percent is not more than 10 percent
        ([0.15, 0.0], "not covered by the rule"),  # a zero gap has neither sign
    ],
)
def test_p4_outcome_follows_the_research_doc(values, expected):
    assert p4_outcome(values, pass_gap=0.10, gap_limit=0.20) == expected
    assert expected in OUTCOMES


@pytest.mark.parametrize("values", [[], [0.05, math.nan], [math.inf]])
def test_p4_outcome_refuses_no_gaps_or_a_non_finite_gap(values):
    with pytest.raises(ValueError):
        p4_outcome(values, pass_gap=0.10, gap_limit=0.20)


@pytest.mark.parametrize(
    "outcome, computed",
    [(PASS, True), (PASS_WITH_GAPS, True), (DIFFERS, False), (UNCOVERED, False)],
)
def test_the_range_waits_until_p4_allows_proceeding(outcome, computed):
    found = range_after_p4(outcome, [1.0, 1.2], threshold=1.1)
    assert found == ((1,) if computed else None)


def test_superposition_range_is_where_mean_fpd_exceeds_the_threshold():
    fpd = [1.0, 1.1, 1.2, 2.0, 1.05, 3.0]
    assert superposition_range(fpd, threshold=1.1) == (2, 3, 5)  # strictly above; need not be contiguous
    assert superposition_range([1.0, 1.05], threshold=1.1) == ()


def write_reference(path, **arrays):
    np.savez(path, **arrays)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_reference_reads_the_standard_arm_only(tmp_path):
    path = tmp_path / "metrics.npz"
    digest = write_reference(
        path,
        sparsity=np.array([0.0, 0.5], dtype=np.float32),
        density=np.array([1.0, 0.5], dtype=np.float32),
        fpd_std=np.array([1.0, 2.0], dtype=np.float32),
        fpd_adv=np.array([0.9, 1.5], dtype=np.float32),
    )
    reference = load_reference(path, digest)
    assert set(reference) == {"sparsity", "fpd_std"}
    assert reference["fpd_std"] == pytest.approx([1.0, 2.0])


def test_reference_with_another_digest_is_refused(tmp_path):
    path = tmp_path / "metrics.npz"
    write_reference(path, sparsity=np.zeros(2), density=np.ones(2), fpd_std=np.ones(2))
    with pytest.raises(ValueError):
        load_reference(path, "0" * 64)


def test_reference_whose_density_is_not_one_minus_sparsity_is_refused(tmp_path):
    path = tmp_path / "metrics.npz"
    digest = write_reference(path, sparsity=np.array([0.0, 0.5]), density=np.array([1.0, 0.4]), fpd_std=np.ones(2))
    with pytest.raises(ValueError):
        load_reference(path, digest)


def test_reference_with_a_non_finite_fpd_is_refused(tmp_path):
    path = tmp_path / "metrics.npz"
    digest = write_reference(
        path, sparsity=np.array([0.0, 0.5]), density=np.array([1.0, 0.5]), fpd_std=np.array([1.0, np.nan])
    )
    with pytest.raises(ValueError):
        load_reference(path, digest)
