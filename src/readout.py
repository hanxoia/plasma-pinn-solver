"""Least-squares readout of hard PINNs from the original interior charges."""

import numpy as np
import torch

from .equation import GRID, N, exact, relative, source
from .model import Potential, ad_residual, derivative, evaluate, restore, tensor

DEFAULT_RCOND = 1e-8
CUTOFFS = (1e-4, 1e-6, DEFAULT_RCOND, 1e-10, 1e-12)
INTERIOR = np.linspace(0, 1, N + 1)[1:-1]


def fit_readout(backbone, rho, rcond=DEFAULT_RCOND):
    """Freeze the features and solve for all output coefficients including bias."""
    rho = np.asarray(rho, dtype=float)
    if rho.shape != INTERIOR.shape or not np.isfinite(rho).all():
        raise ValueError(f"Expected {N-1} finite charge values")
    if not 0 < rcond < 1:
        raise ValueError("rcond must lie strictly between 0 and 1")
    x = tensor(INTERIOR).requires_grad_(True)
    basis = backbone.grounded_basis(x)
    columns = [-derivative(derivative(b, x), x) for b in basis.unbind(dim=1)]
    matrix = torch.cat(columns, dim=1).detach().numpy()
    coef, _, rank, _ = np.linalg.lstsq(matrix, rho, rcond=rcond)
    fitted = backbone.with_readout(coef)
    return fitted, {"rank": int(rank), "coefficient_l2": fitted.readout_norm()}


def solve_readout(folder, case, method, seed, rcond=DEFAULT_RCOND):
    """Use trained features or the untrained initialization with the same seed."""
    if method == "random":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = Potential("hard")
    elif method == "refit":
        net = restore(folder, case, "hard", seed)
    else:
        raise ValueError("Readout method must be refit or random")
    return fit_readout(net, source(case, INTERIOR), rcond)


def readout_sweep(folder, case, seed):
    """Score each fit in double precision, then replay it in single precision."""
    ref_phi, ref_field = exact(case, GRID)
    stride = (len(GRID) - 1) // N
    rows = []
    for method in ("hard", "refit", "random"):
        for cutoff in (("",) if method == "hard" else CUTOFFS):
            if method == "hard":
                model = restore(folder, case, method, seed)
                info = {"rank": "", "coefficient_l2": model.readout_norm()}
            else:
                model, info = solve_readout(folder, case, method, seed, cutoff)
            phi, field, charge = evaluate(model, GRID)
            # Each model is disposable. Only the inference path changes dtype.
            phi32, field32, _ = evaluate(model.float(), GRID)
            residual = charge[stride:-stride:stride] - source(case, INTERIOR)
            rows.append({
                "case": case, "seed": seed, "method": method, "rcond": cutoff, **info,
                "phi_rel_l2": relative(phi, ref_phi), "field_rel_l2": relative(field, ref_field),
                "phi32_rel_l2": relative(phi32, ref_phi), "field32_rel_l2": relative(field32, ref_field),
                "collocation_rms": float(np.sqrt(np.mean(residual**2))),
                "ad_rms": ad_residual(case, charge),
            })
    return rows
