"""Analytic manufactured solutions and a tridiagonal finite difference solver."""

import numpy as np
from scipy.linalg import solve_banded

CASES = {"sine": ((1, 1.0),), "multi": ((1, 1.0), (6, 0.08))}
N = 64
GRID = np.linspace(0, 1, 1025)
SEEDS = (7, 19, 42)


def exact(case, x):
    """Dimensionless potential and electric field, for evaluation only."""
    potential = np.zeros_like(x, dtype=float)
    field = np.zeros_like(x, dtype=float)
    for k, amp in CASES[case]:
        wave = np.pi * k
        potential += amp * np.sin(wave * x)
        field -= amp * wave * np.cos(wave * x)
    return potential, field


def source(case, x):
    """Prescribed charge density for -phi'' = rho."""
    return sum(a * (k * np.pi)**2 * np.sin(k * np.pi * x) for k, a in CASES[case])


def fd(case, n=N):
    """n equal intervals with grounded ends. Only n-1 interior unknowns."""
    if n < 3:
        raise ValueError("Need at least three intervals")
    nodes = np.linspace(0, 1, n + 1)
    band = np.zeros((3, n - 1))
    band[0, 1:] = band[2, :-1] = -1
    band[1] = 2
    values = np.zeros_like(nodes)
    rhs = source(case, nodes[1:-1]) / n**2
    values[1:-1] = solve_banded((1, 1), band, rhs)
    return nodes, values


def interpolate(nodes, values, query):
    # Second-order nodal gradient, then linear interpolation of each observable.
    field = -np.gradient(values, nodes, edge_order=2)
    return np.interp(query, nodes, values), np.interp(query, nodes, field)


def relative(pred, ref):
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def metrics(case, potential, field):
    """Evaluate on the common dense grid. Compare the same discrete operator too."""
    phi, electric = exact(case, GRID)
    stride = (len(GRID) - 1) // N
    nodal = potential[::stride]
    rhs = source(case, GRID[::stride][1:-1])
    return {
        "phi_rel_l2": relative(potential, phi),
        "phi_max": float(np.max(np.abs(potential - phi))),
        "field_rel_l2": relative(field, electric),
        "boundary_max": float(max(abs(potential[0]), abs(potential[-1]))),
        "stencil_rms": float(np.sqrt(np.mean((-np.diff(nodal, 2) * N**2 - rhs)**2))),
    }
