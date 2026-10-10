"""Check the new Sections 13-21 numbers: pair crossings, pentagon risk/crossing, bound examples."""

import itertools
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

Phi = ndtr


def pair_risk(p1, p2, I1, I2, s, a, c):
    q, q3, qm = Phi(-a / (2 * s)), Phi(-3 * a / (2 * s)), Phi(-c / (2 * s))
    P00, P10, P01, P11 = (1 - p1) * (1 - p2), p1 * (1 - p2), (1 - p1) * p2, p1 * p2
    Rp = (
        (I1 + I2) * P00 * q
        + P10 * (I1 * q + I2 * q3)
        + P01 * (I1 * q3 + I2 * q)
        + P11 * (I1 + I2) * (1 - q)
    )
    Rm = min(I1 * qm + I2 * p2, I2 * qm + I1 * p1)
    return Rp - Rm


for a, c, label in (
    (1.0, 1.0, "equal amplitude"),
    (1 / math.sqrt(2), 1.0, "equal energy"),
):
    r = brentq(lambda s, a=a, c=c: pair_risk(0.2, 0.2, 1, 1, s, a, c), 1e-3, 5)
    print(
        f"pair crossing p=.2 {label}: sigma={r:.9f}  (student: 0.658349502 / 0.279938913)"
    )
# clean limit check: Rp=2p^2, Rm=p -> p<1/2
print("clean pair: Rp-Rm at p=.3:", 2 * 0.09 - 0.3, " at p=.6:", 2 * 0.36 - 0.6)

# pentagon n=5, m=2
B = np.array(list(itertools.product([0.0, 1.0], repeat=5)))
k = B.sum(1)
alpha = 2 * np.pi * np.arange(5) / 5
V = np.array([np.cos(alpha), np.sin(alpha)])
W = V * np.sqrt(2 / 5)
t = np.full(5, np.sqrt(2 / 5) / 2)
means = B @ W.T @ V
print("pentagon energy:", (W * W).sum(), " WW^T:", np.round(W @ W.T, 12).tolist())


def pent_risk(p, s):
    prob = p**k * (1 - p) ** (5 - k)
    err = (
        ((means > t) != B).astype(float)
        if s == 0
        else Phi(-(2 * B - 1) * (means - t) / s)
    )
    return float(prob @ err.sum(1))


def mono_risk(p, s):
    return 3 * p if s == 0 else 2 * Phi(-1 / (2 * s)) + 3 * p


print(
    f"pentagon clean risk p=.2: {pent_risk(0.2, 0):.5f} (student .40352); mono {mono_risk(0.2, 0):.5f}"
)
r = brentq(lambda s: pent_risk(0.2, s) - mono_risk(0.2, s), 1e-3, 2)
print(f"pentagon crossing p=.2: sigma={r:.8f} (student .17108537)")
# does the pentagon beat mono clean for all p? and where is the clean boundary
for p in (0.1, 0.2, 0.3, 0.4, 0.5):
    print(f"  clean p={p}: pentagon {pent_risk(p, 0):.4f} mono {mono_risk(p, 0):.4f}")
# bound examples
print("Phi(-2.5) =", Phi(-2.5), " exp(-3.125) =", math.exp(-3.125))
print(
    "MGF optimizer example: -(2-sqrt3) =",
    -(2 - math.sqrt(3)),
    " vs -1/4; diff",
    -(2 - math.sqrt(3)) + 0.25,
)
# Bayes threshold example sanity
a_, s_, p_ = 1.0, 0.5, 0.05
print("Bayes threshold a=1,s=.5,p=.05:", a_ / 2 + s_**2 / a_ * math.log((1 - p_) / p_))
# input-noise <-> code-noise equivalence under equal energy (pair) and tight frame (pentagon)
print(
    "pair: W W^T equal-energy a=1/sqrt2 ->",
    2 * (1 / math.sqrt(2)) ** 2,
    " mono c=1 ->",
    1.0,
)
