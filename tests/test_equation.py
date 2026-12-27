import numpy as np
import pytest

from src.equation import CASES, GRID, N, exact, fd, interpolate, metrics, source
from src.run import fd_sweep


@pytest.mark.parametrize("case", CASES)
def test_manufactured_solution(case):
    x = np.linspace(0.05, 0.95, 17)
    h = 1e-5
    v, e = exact(case, x)
    plus, minus = exact(case, x + h), exact(case, x - h)
    np.testing.assert_allclose(e, -(plus[0] - minus[0]) / (2 * h), atol=1e-7)
    np.testing.assert_allclose(source(case, x), (plus[1] - minus[1]) / (2 * h), atol=1e-6)
    np.testing.assert_allclose(exact(case, np.array([0, 1]))[0], 0, atol=1e-14)


@pytest.mark.parametrize("case", CASES)
def test_fd_convergence_and_residual(case):
    x, y = fd(case)
    assert len(x) == len(y) == N + 1
    assert y[0] == y[-1] == 0
    np.testing.assert_allclose(-np.diff(y, 2) * N**2, source(case, x[1:-1]), atol=1e-10)
    scores = metrics(case, *interpolate(x, y, GRID))
    assert scores["phi_rel_l2"] < .001
    assert scores["field_rel_l2"] < .02
    assert scores["stencil_rms"] < 1e-10
    assert 1.99 < fd_sweep(case)[-1]["order"] < 2.01


def test_invalid_grid():
    with pytest.raises(ValueError):
        fd("sine", 2)


def test_fd_mode_amplitude():
    x, y = fd("sine")
    ratio = (np.pi / (2 * N * np.sin(np.pi / (2 * N))))**2
    np.testing.assert_allclose(y, ratio * np.sin(np.pi*x), atol=1e-12)
