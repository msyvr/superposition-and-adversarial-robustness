"""Independent check of the student's toy-model derivations (Sections 7-10 of the notes)."""

import math
from fractions import Fraction as Fr

import numpy as np

S = Fr(1, 5)
p = 1 - S
pi1 = (1 - S**2) / 2
pi0 = (1 + S**2) / 2
print("priors  pi0 =", float(pi0), " pi1 =", float(pi1))

# ---- event-weighted raw moments (unnormalized) ----
# class 1: X1>X2. Cases: X1 active & X2=0 (prob pS), both active u>v (prob p^2/2)
E = {}
E["X1|1"] = p * S / 2 + p**2 / 3
E["X1^2|1"] = p * S / 3 + p**2 / 4
E["X2|1"] = p**2 / 6
E["X2^2|1"] = p**2 / 12
E["X1X2|1"] = p**2 / 8
E["X1|0"] = p**2 / 6
E["X1^2|0"] = p**2 / 12
E["X2|0"] = p * S / 2 + p**2 / 3
E["X2^2|0"] = p * S / 3 + p**2 / 4
E["X1X2|0"] = p**2 / 8


def moments(w1, w2):
    """nu = w1*X1 - w2*X2. Returns (mu0, mu1, a0, a1, v0, v1) exact Fractions."""
    out = []
    for c, pi in ((0, pi0), (1, pi1)):
        m1 = w1 * E[f"X1|{c}"] - w2 * E[f"X2|{c}"]
        m2 = (
            w1**2 * E[f"X1^2|{c}"]
            - 2 * w1 * w2 * E[f"X1X2|{c}"]
            + w2**2 * E[f"X2^2|{c}"]
        )
        out.append((m1 / pi, m2 / pi))
    (mu0, a0), (mu1, a1) = out
    return mu0, mu1, a0, a1, a0 - mu0**2, a1 - mu1**2


def J(mu0, mu1, v0, v1):
    return float(mu1 - mu0) / math.sqrt(float(v0) * float(v1))


mono = moments(Fr(1), Fr(0))
poly = moments(Fr(1), Fr(1))
for name, (mu0, mu1, a0, a1, v0, v1) in (("mono", mono), ("poly", poly)):
    print(
        f"{name}: mu0={float(mu0):.6f} mu1={float(mu1):.6f} v0={float(v0):.6f} v1={float(v1):.6f}  J={J(mu0, mu1, v0, v1):.4f}"
    )

# closed forms claimed (7.9, 7.10, 7.14, 7.15)
cf = {
    "mu_m0": (1 - S) ** 2 / (3 * (1 + S**2)),
    "a_m0": (1 - S) ** 2 / (6 * (1 + S**2)),
    "mu_m1": (2 + S) / (3 * (1 + S)),
    "a_m1": (3 + S) / (6 * (1 + S)),
    "mu_p0": -(1 - S) * (1 + 2 * S) / (3 * (1 + S**2)),
    "a_p0": (1 - S) * (1 + 3 * S) / (6 * (1 + S**2)),
    "mu_p1": (1 + 2 * S) / (3 * (1 + S)),
    "a_p1": (1 + 3 * S) / (6 * (1 + S)),
}
chk = {
    "mu_m0": mono[0],
    "mu_m1": mono[1],
    "a_m0": mono[2],
    "a_m1": mono[3],
    "mu_p0": poly[0],
    "mu_p1": poly[1],
    "a_p0": poly[2],
    "a_p1": poly[3],
}
print("closed-form checks:", {k: (cf[k] == chk[k]) for k in cf})


# general weights (10.1-10.4) check at w1=1, w2=1/2 and w1=3, w2=2
def cf_general(w1, w2):
    mu0 = (1 - S) * ((w1 - 2 * w2) - (w1 + w2) * S) / (3 * (1 + S**2))
    mu1 = ((2 * w1 - w2) + (w1 + w2) * S) / (3 * (1 + S))
    a0 = (
        (1 - S)
        * (w1**2 - 3 * w1 * w2 + 3 * w2**2 - (w1**2 - 3 * w1 * w2 - w2**2) * S)
        / (6 * (1 + S**2))
    )
    a1 = (3 * w1**2 - 3 * w1 * w2 + w2**2 + (w1**2 + 3 * w1 * w2 - w2**2) * S) / (
        6 * (1 + S)
    )
    return mu0, mu1, a0, a1


for w1, w2 in ((Fr(1), Fr(1, 2)), (Fr(3), Fr(2)), (Fr(1), Fr(1)), (Fr(1), Fr(0))):
    g = moments(w1, w2)[:4]
    c = cf_general(w1, w2)
    print(f"general w=({w1},{w2}) formulas match:", all(g[i] == c[i] for i in range(4)))

# d v0 / d w2 at w2=0 (claim: can be negative at S=0.2)
eps = Fr(1, 10**6)
v0_0 = moments(Fr(1), Fr(0))[4]
v0_e = moments(Fr(1), eps)[4]
print("dv0/dw2 at w2=0 ~", float((v0_e - v0_0) / eps))


# ---- label noise (Bayes-rule mixtures) ----
def noisy_J(rep, eta):
    mu0, mu1, _a0, _a1, v0, v1 = [float(x) for x in rep]
    P0, P1 = float(pi0), float(pi1)
    pt0 = (1 - eta) * P0 + eta * P1
    pt1 = eta * P0 + (1 - eta) * P1
    a00, a01 = (1 - eta) * P0 / pt0, eta * P1 / pt0
    a10, a11 = eta * P0 / pt1, (1 - eta) * P1 / pt1
    D = mu1 - mu0
    mt0 = a00 * mu0 + a01 * mu1
    mt1 = a10 * mu0 + a11 * mu1
    vt0 = a00 * v0 + a01 * v1 + a00 * a01 * D**2
    vt1 = a10 * v0 + a11 * v1 + a10 * a11 * D**2
    return (mt1 - mt0) / math.sqrt(vt0 * vt1), vt0, vt1


def bisect(f, lo, hi, it=200):
    flo = f(lo)
    for _ in range(it):
        mid = (lo + hi) / 2
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


eta_x = bisect(lambda e: noisy_J(mono, e)[0] - noisy_J(poly, e)[0], 1e-6, 0.499)
print(f"label-noise J crossing eta = {eta_x:.6f}   (student: 0.242715)")
print(
    f"at eta=0.25: Jm={noisy_J(mono, 0.25)[0]:.5f} Jp={noisy_J(poly, 0.25)[0]:.5f}  (student: 2.10332, 2.09223)"
)


# Tp - Tm identity (8.8)
def T(rep, eta):
    _, vt0, vt1 = noisy_J(rep, eta)
    return vt0 * vt1 / (float(rep[4]) * float(rep[5]))


for eta in (0.1, 0.25, 0.4):
    lhs = T(poly, eta) - T(mono, eta)
    rhs = (
        292032
        * eta
        * (1 - eta)
        * (13156 + 65501 * eta * (1 - eta))
        / (15341 * (13 - eta) ** 2 * (12 + eta) ** 2)
    )
    print(f"eta={eta}: Tp-Tm={lhs:.8f}  formula={rhs:.8f}  diff={lhs - rhs:.2e}")


# ---- input noise ----
def Jn(rep, lam, k):
    mu0, mu1, _a0, _a1, v0, v1 = [float(x) for x in rep]
    return (mu1 - mu0) / math.sqrt((v0 + k * lam**2) * (v1 + k * lam**2))


lam_x = bisect(lambda l: Jn(mono, l, 1) - Jn(poly, l, 2), 1e-6, 5.0)
print(f"input-noise J crossing lambda = {lam_x:.6f}   (student: 0.547927)")

# ---- Bayes error, clean mono ----
Sf, pf = float(S), float(p)
ustar = (0.5 - Sf) / pf
Rm = pf * ((Sf * ustar + pf * ustar**2 / 2) + pf * (1 - ustar) ** 2 / 2)
print(f"clean mono Bayes error = {Rm:.4f}  u*={ustar}  (student: 0.23, 0.375)")

# ---- Monte Carlo threshold classifier under input noise ----
rng = np.random.default_rng(0)


def sample(N):
    x = (rng.random((N, 2)) >= Sf) * rng.random((N, 2))
    y = (x[:, 0] > x[:, 1]).astype(int)
    return x, y


def best_threshold(v, y):
    # minimize training error over candidate thresholds (grid on quantiles)
    ts = np.quantile(v, np.linspace(0.001, 0.999, 2001))
    best = (1.0, None)
    for t in ts:
        err = np.mean((v > t).astype(int) != y)
        if err < best[0]:
            best = (err, t)
    return best[1]


for lam in (0.6, 1.0):
    xtr, ytr = sample(200_000)
    xte, yte = sample(400_000)
    ntr = rng.normal(0, lam, xtr.shape)
    nte = rng.normal(0, lam, xte.shape)
    for name, f in (
        ("mono", lambda x, n: x[:, 0] + n[:, 0]),
        ("poly", lambda x, n: x[:, 0] - x[:, 1] + n[:, 0] - n[:, 1]),
    ):
        t = best_threshold(f(xtr, ntr), ytr)
        err = np.mean((f(xte, nte) > t).astype(int) != yte)
        print(f"lambda={lam} {name}: test error={err:.4f}")
print(
    "(student: lam 0.6 -> mono 0.3742 poly 0.3388; lam 1.0 -> mono 0.4204 poly 0.3960)"
)

# ---- The scale test and the claim: symmetric label flips leave the Bayes boundary unchanged ----
# Clean poly with sign rule has zero error; under eta flips, pop. Bayes rule unchanged -> error = eta exactly.
print(
    "poly under label flips eta: Bayes error = eta (boundary unchanged). mono: eta + (1-2eta)*Rm =",
    0.25 + 0.5 * Rm,
)
