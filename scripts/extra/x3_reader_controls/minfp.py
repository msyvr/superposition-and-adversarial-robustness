"""EXTRA only. Prescribed-length frame potential minimization.
Casazza, Fickus, Kovacevic, Leon and Tremain (2006), irregular case.
No claim of minimizing unweighted cosine or distance to the input.
"""

import torch
from torch.linalg import cholesky, solve_triangular, svd


def demand(ok, label):
    if not ok:
        raise ValueError(label)


def partition(sq, m):
    # Excessively long columns get orthogonal axes. Include ties in that block.
    ind = torch.argsort(sq, descending=True, stable=True)
    r = 0
    while r < m:
        tail = sq[ind[r:]]
        if not len(tail):
            return ind, r, 0.0
        a = float(tail.sum()) / (m - r)
        if float(tail[0]) < a:
            return ind, r, a
        r += 1
    demand(r == len(sq), "impossible partition")
    return ind, r, 0.0


def radial(z, target):
    """Whiten column-scaled tail. Newton steps match projection diagonal."""
    k, n = z.shape
    demand(k < n and (target > 0).all() and (target < 1).all(), "tail capacity")
    u = torch.zeros_like(target)

    def eval_at(v):
        x = z * (v / 2).exp()
        q = solve_triangular(cholesky(x @ x.T), x, upper=False)
        return q, q.square().sum(0) - target

    q, g = eval_at(u)
    for it in range(80):
        if (g.abs() / target).max() < 2.0e-11:
            return q, it
        # H = diag(leverage) - (Q^T Q) squared entrywise. Fix constant gauge.
        h = torch.diag(g + target) - (q.T @ q).square()
        step = torch.linalg.solve(h + 1 / n, g)
        eta = min(1.0, 6.0 / max(1.0e-12, float(step.abs().max())))
        for _ in range(25):
            trial = u - eta * step
            qt, gt = eval_at(trial)
            if gt.norm() < g.norm():
                u, q, g = trial, qt, gt
                break
            eta *= 0.5
        else:
            raise ValueError("no residual descent")
    raise ValueError("unresolved tail")


def construct(d):
    d = d.double()
    m, n = d.shape
    lengths = d.norm(dim=0)
    demand(n > 1 and torch.isfinite(d).all() and (lengths > 0).all(), "input")
    idx, r, a = partition(lengths.square(), m)
    big, small = idx[:r], idx[r:]
    y = torch.zeros_like(d)
    y[torch.arange(r), big] = lengths[big]
    iterations = 0
    if len(small):
        if r:
            basis = torch.linalg.qr(d[:, big], mode="complete").Q[:, r:]
            z = basis.T @ d[:, small]
        else:
            z = d[:, small]
        q, iterations = radial(z, lengths[small].square() / a)
        y[r:, small] = q * (lengths[small] / q.norm(dim=0))
    # Orient the resulting Gram matrix by orthogonal Procrustes.
    u, _, vt = svd(d @ y.T, full_matrices=False)
    f = (u @ vt) @ y
    return f, certify(d, f, iterations)


def certify(d, f, steps):
    m, n = d.shape
    l = d.norm(dim=0)
    idx, r, a = partition(l.square(), m)
    big, tail = idx[:r], idx[r:]
    bound = float(l[big].pow(4).sum()) + (m - r) * a * a
    fp = float((f @ f.T).square().sum())
    rel = float(((f.norm(dim=0) - l) / l).abs().max())
    unit = f[:, big] / l[big]
    resid = f[:, tail] @ f[:, tail].T - a * (
        torch.eye(m, dtype=d.dtype) - unit @ unit.T
    )
    orth = float((unit.T @ unit - torch.eye(r, dtype=d.dtype)).norm())
    err = float(resid.norm()) / bound**0.5
    demand(
        torch.isfinite(f).all()
        and rel < 1e-12
        and orth < 1e-9
        and err < 1e-8
        and abs(fp / bound - 1.0) < 1e-9,
        "frame certificate",
    )
    return {
        "converged": True,
        "rows": m,
        "columns": n,
        "isolated": r,
        "isolated_indices": big.tolist(),
        "residual_alpha": a,
        "iterations": steps,
        "max_relative_norm_change": rel,
        "frame_potential": fp,
        "lower_bound": bound,
        "residual_error": err,
        "orth_error": orth,
        "source_potential": float((d @ d.T).square().sum()),
        "method": "prescribed-norm minimum potential",
        "relative_distance": float((f - d).norm() / d.norm()),
    }


def frame(d, iters, tol, tightness):
    from iuha import x3

    if float(d.square().sum(0).max()) <= float(d.square().sum()) / len(d):
        f, rec = x3.nearest_tight_frame_keeping_norms(d, iters, tol, tightness)
        if rec["converged"]:
            certify(d, f, rec["iterations"])
            return f, rec
    return construct(d)
