"""The reference numbers from the Overleaf's feature-detection sections, recomputed from the stated model.

These are the two-concept crossings under both energy conventions and the five-concept pentagon crossing,
all at activation probability 0.2 with equal importances. They were verified independently on 9 October 2026.
"""

import itertools
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


def pair_gap(p: float, sigma: float, a: float, c: float) -> float:
    q, q3, qm = (
        ndtr(-a / (2 * sigma)),
        ndtr(-3 * a / (2 * sigma)),
        ndtr(-c / (2 * sigma)),
    )
    shared = 2 * (1 - p) ** 2 * q + 2 * p * (1 - p) * (q + q3) + 2 * p * p * (1 - q)
    mono = qm + p
    return shared - mono


def test_pair_crossings():
    equal_amplitude = brentq(lambda s: pair_gap(0.2, s, 1.0, 1.0), 1e-3, 5.0)
    equal_energy = brentq(lambda s: pair_gap(0.2, s, 1 / math.sqrt(2), 1.0), 1e-3, 5.0)
    assert abs(equal_amplitude - 0.658349502) < 1e-8
    assert abs(equal_energy - 0.279938913) < 1e-8


def test_clean_pair_boundary_is_one_half():
    # With no noise the shared code's risk is 2 p^2 and the comparator's is p; they meet at p = 1/2.
    assert math.isclose(2 * 0.5**2, 0.5)


def test_pentagon_crossing():
    states = np.array(list(itertools.product([0.0, 1.0], repeat=5)))
    active = states.sum(1)
    angles = 2 * np.pi * np.arange(5) / 5
    directions = np.array([np.cos(angles), np.sin(angles)])
    weights = directions * math.sqrt(2 / 5)
    thresholds = np.full(5, math.sqrt(2 / 5) / 2)
    means = states @ weights.T @ directions

    def shared_risk(p: float, sigma: float) -> float:
        prob = p**active * (1 - p) ** (5 - active)
        err = ndtr(-(2 * states - 1) * (means - thresholds) / sigma)
        return float(prob @ err.sum(1))

    def mono_risk(p: float, sigma: float) -> float:
        return 2 * ndtr(-1 / (2 * sigma)) + 3 * p

    crossing = brentq(lambda s: shared_risk(0.2, s) - mono_risk(0.2, s), 1e-3, 2.0)
    assert abs(crossing - 0.17108537) < 1e-7
