"""Grounded Poisson problems on a line and the unit square, dimensionless."""

import numpy as np

FULL_ORDER = 9
FIT_ORDER = 5


def spectrum(source, query):
    """DST-I sine basis using all interior samples, evaluated at arbitrary points."""
    n = len(source) + 1
    omega = np.arange(1, n)*np.pi
    x = np.arange(1, n)/n
    coeff = 2/n * (np.sin(np.outer(x, omega)).T @ source) / omega**2
    return (np.sin(np.outer(query, omega)) @ coeff,
            -np.cos(np.outer(query, omega)) @ (omega*coeff))


def modes(order):
    return np.indices((order, order)).reshape(2, -1).T + 1


def forward_matrix(points, order=5):
    """Map sine charge coefficients to sensor voltages, with zero boundary values."""
    points = np.asarray(points)
    if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
            or np.any((points < 0) | (points > 1)) or order < 1):
        raise ValueError("Expected (x,y) points on the unit square and a positive order")
    omega = np.pi * modes(order)
    basis = np.sin(points[:, None, :] * omega).prod(2)
    return basis / (omega**2).sum(1)


def invert(matrix, voltages, penalty):
    """Minimum norm at zero. Positive penalties are relative to the largest σ²."""
    if penalty < 0 or not np.isfinite(penalty):
        raise ValueError("Penalty must be non-negative")
    if penalty == 0:
        return np.linalg.lstsq(matrix, voltages.T, rcond=None)[0].T
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    if s[0] == 0:
        raise ValueError("No observable modes")
    filt = s / (s**2 + penalty*s[0]**2)
    return ((voltages @ u) * filt) @ vt


def train_branch(matrix, sources, seed, steps):
    """Learn an inverse map to 25 sine coefficients with a fixed PDE decoder."""
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    a = torch.as_tensor(matrix, dtype=torch.float32)
    c = torch.as_tensor(sources, dtype=torch.float32)
    v = c @ a.T
    scale = v.square().mean().sqrt()
    model = nn.Sequential(nn.Linear(len(a), 96), nn.Tanh(), nn.Linear(96, len(a.T)))
    optim = torch.optim.Adam(model.parameters(), lr=.005)
    for _ in range(steps):
        idx = torch.randint(len(c), (96,))
        noisy = v[idx]/scale + .01*torch.randn_like(v[idx])
        pred = model(noisy)
        data_loss = (pred - c[idx]).square().mean()
        consistency = ((pred @ a.T - v[idx])/scale).square().mean()
        optim.zero_grad()
        (data_loss + .05*consistency).backward()
        optim.step()

    @torch.no_grad()
    def infer(volts):
        return model(torch.as_tensor(volts, dtype=torch.float32)/scale).numpy()
    return infer


def _maps(truth, predictions):
    axis = np.linspace(0, 1, 25)
    x, y = np.meshgrid(axis, axis)
    points = np.column_stack([x.ravel(), y.ravel()])
    h = forward_matrix(points, FULL_ORDER)
    rho_basis = h * (np.pi**2 * (modes(FULL_ORDER)**2).sum(1))
    fields = {"truth": rho_basis @ truth[0]}
    fields.update({method: rho_basis @ values[0] for method, values in predictions.items()})
    return [dict(x=p[0], y=p[1], **{k: v[i] for k, v in fields.items()})
            for i, p in enumerate(points)]


def audit(starts=(7, 19, 42), steps=500):
    """Report relative errors per held-out source, then median and tail per seed."""
    rows, example = [], []
    k = modes(FULL_ORDER)
    keep = k.max(1) <= FIT_ORDER
    lam = np.pi**2 * (k*k).sum(1)
    for seed in starts:
        rng = np.random.default_rng(seed)
        sensors = rng.uniform(.02, .98, (64, 2))
        prior = 2/(modes(FIT_ORDER)**2).sum(1)
        training = rng.normal(size=(768, keep.sum())) * prior
        smooth = np.zeros((96, len(k)))
        smooth[:, keep] = rng.normal(size=(96, keep.sum()))*prior
        rough = smooth.copy()
        rough[:, ~keep] = .12*rng.normal(size=(96, (~keep).sum()))
        unit_noise = rng.normal(size=(96, 64))
        for count in (12, 32, 64):
            full = forward_matrix(sensors[:count], FULL_ORDER)
            a = full[:, keep]
            branch = train_branch(a, training, seed, steps)
            for family, truth in (("smooth", smooth), ("rough", rough)):
                voltage = truth @ full.T
                rms = np.sqrt(np.mean(voltage**2, axis=1, keepdims=True))
                for noise in (0., .01, .05):
                    measured = voltage + noise*rms*unit_noise[:, :count]
                    estimates = {"minimum": invert(a, measured, 0.),
                                 "ridge": invert(a, measured, 1e-3),
                                 "smooth_prior": invert(a*prior, measured, 1e-5)*prior,
                                 "neural": branch(measured)}
                    maps = {}
                    for method, coeff in estimates.items():
                        pred = np.zeros_like(truth)
                        pred[:, keep] = coeff
                        maps[method] = pred
                        # Sine orthogonality gives continuous relative L2 ratios.
                        def norm(z):
                            return np.linalg.norm(z, axis=1)
                        err = pred - truth
                        rho = norm(err)/norm(truth)
                        phi = norm(err/lam)/norm(truth/lam)
                        field = norm(err/np.sqrt(lam))/norm(truth/np.sqrt(lam))
                        rows.append(dict(seed=seed, sensors=count, family=family, noise=noise,
                                         method=method, rank=np.linalg.matrix_rank(a),
                                         rho=np.median(rho), p90=np.quantile(rho, .9),
                                         phi=np.median(phi), field=np.median(field),
                                         floor=np.median(norm(truth[:, ~keep])/norm(truth))))
                    if seed == starts[0] and count == 32 and family == "rough" and noise == .01:
                        example = _maps(truth, maps)
    return rows, example


def l_error(n):
    """Manufactured Dirichlet test on a square minus the upper right quadrant."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    if n < 4 or n % 2:
        raise ValueError("Use an even number of intervals so the notch aligns")
    i, j = np.mgrid[1:n, 1:n]
    interior = (i < n//2) | (j < n//2)
    i, j = i[interior], j[interior]
    ids = np.full((n+1, n+1), -1, dtype=int)
    idx = np.arange(len(i))
    ids[i, j] = idx
    x, y = i/n, j/n
    w = 2*np.pi
    exact = x + y + np.sin(w*x)*np.sin(w*y)
    eps = 1 + x + y
    rhs = (2*w*w*eps*np.sin(w*x)*np.sin(w*y) - 2 - w*np.sin(w*(x+y)))/n**2
    rows, cols, vals = [idx], [idx], [4*eps]
    for di, dj in ((0, 1), (1, 0), (-1, 0), (0, -1)):
        neighbor = ids[i+di, j+dj]
        within = neighbor >= 0
        face = eps + (di+dj)/(2*n)
        rows.append(idx[within])
        cols.append(neighbor[within])
        vals.append(-face[within])
        # Both the outer boundary and the notch have Dirichlet data x+y.
        rhs[~within] += (face*(x+y+(di+dj)/n))[~within]
    system = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))))
    # The error vanishes at Dirichlet nodes. Include the boundary mass of the
    # reference via its continuous norm over the three half-size squares.
    exact_norm = np.sqrt(25/32 - 3/np.pi**2)
    return np.linalg.norm(spsolve(system.tocsr(), rhs) - exact)/(n*exact_norm)
