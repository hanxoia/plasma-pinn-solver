"""Repeated Poisson solves. Only training snapshots enter the reduced basis."""

import numpy as np
from scipy.fft import dstn, idstn
from scipy.sparse import diags
from scipy.sparse.linalg import cg, LinearOperator, splu
from threadpoolctl import threadpool_limits


def operator(n, medium):
    """Cell-face fluxes, n by n interior nodes, homogeneous Dirichlet walls."""
    def eps(x, y):
        if medium == "unit":
            return np.ones_like(x, dtype=float)
        if medium == "smooth":
            return 2 + .8*np.sin(2*np.pi*x)*np.sin(2*np.pi*y)
        if medium == "inclusion":
            return 1 + 19*((x-.62)**2+(y-.48)**2 < .22**2)
        raise ValueError(medium)
    h = 1/(n+1)
    x, y = np.meshgrid(np.arange(1, n+1)*h, np.arange(1, n+1)*h)
    right, up = eps(x+h/2, y), eps(x, y+h/2)
    diagonal = right + up + eps(x-h/2, y) + eps(x, y-h/2)
    right[:, -1] = 0
    r, u = -right.ravel()[:-1], -up.ravel()[:-n]
    return diags([u, r, diagonal.ravel(), r, u], [-n, -1, 0, 1, n], format="csr")/h**2


def spectral_inverse(n):
    eig = 4*(n+1)**2 * np.sin(np.pi*np.arange(1, n+1)/(2*(n+1)))**2
    denom = eig[:, None] + eig[None, :]
    def apply(v):
        coef = dstn(v.reshape(n, n), type=1, norm="ortho")
        return idstn(coef/denom, type=1, norm="ortho").ravel()
    return LinearOperator((n*n, n*n), matvec=apply, dtype=float)


def coarse_map(a, basis):
    """Galerkin projection with the current coefficient and a frozen basis."""
    projected = basis.T @ (a @ basis)
    transform = np.linalg.solve(projected, basis.T)
    return lambda rhs: basis @ (transform @ rhs)


def solve(a, b, guess, preconditioner, limit=1500):
    """Validate the true residual independently of the CG recurrence."""
    iterations = 0
    def count(_):
        nonlocal iterations
        iterations += 1
    norm = np.linalg.norm(b)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Require a finite nonzero source for relative error")
    if np.linalg.norm(b - a @ guess)/norm <= 1e-8:
        return guess, 0, np.linalg.norm(b-a @ guess)/norm, True
    field, info = cg(a, b, x0=guess, rtol=1e-8, atol=0, M=preconditioner,
                     callback=count, maxiter=limit)
    residual = np.linalg.norm(b - a @ field) / norm
    return field, iterations, residual, bool(info == 0 and residual <= 1e-8)


def sources(n, count, seed, high=False):
    """Draw continuous sine coefficients, sampled on the requested grid."""
    k = np.arange(8, 14) if high else np.arange(1, 7)
    s = np.sin(np.pi*np.outer(np.arange(1, n+1)/(n+1), k))
    coefficients = np.random.default_rng(seed).standard_normal((count, len(k), len(k)))
    coefficients /= np.sqrt(k[:, None]**2 + k[None, :]**2)
    return (s @ coefficients @ s.T).reshape(count, -1).T


def experiment(n, samples=16):
    ref = operator(n, "smooth")
    snapshots = splu(ref.tocsc()).solve(sources(n, 64, 123))
    basis = np.linalg.svd(snapshots, full_matrices=False)[0][:, :12]
    preconditioner = spectral_inverse(n)
    rows = []
    for group in ("smooth", "frequency", "inclusion"):
        a = operator(n, "inclusion") if group == "inclusion" else ref
        direct = splu(a.tocsc())
        warm = coarse_map(a, basis)
        for i, b in enumerate(sources(n, samples, 456, high=group == "frequency").T):
            exact = direct.solve(b)
            start = warm(b)
            for method in ("CG", "POD", "DST", "Both"):
                guess = start if method in ("POD", "Both") else np.zeros_like(b)
                pre = preconditioner if method in ("DST", "Both") else None
                value, steps, residual, passed = solve(a, b, guess, pre)
                rows.append(dict(grid=n, group=group, sample=i, method=method,
                                 initial=np.linalg.norm(guess-exact)/np.linalg.norm(exact),
                                 iterations=steps, residual=residual, passed=passed,
                                 relative=np.linalg.norm(value-exact)/np.linalg.norm(exact)))
    return rows


def tables():
    with threadpool_limits(limits=1):
        rows = experiment(31) + experiment(63)
    summary = []
    for grid in (31, 63):
        for group in ("smooth", "frequency", "inclusion"):
            for method in ("CG", "POD", "DST", "Both"):
                sample = [r for r in rows if (r["grid"], r["group"], r["method"])
                          == (grid, group, method)]
                summary.append(dict(grid=grid, group=group, method=method,
                                    initial=np.median([r["initial"] for r in sample]),
                                    steps=np.median([r["iterations"] for r in sample]),
                                    worst=max(r["relative"] for r in sample),
                                    residual=max(r["residual"] for r in sample),
                                    failed=sum(not r["passed"] for r in sample)))
    return dict(summary=summary, trials=rows)


if __name__ == "__main__":
    from .export import transfer
    transfer(tables, ('trials',))
