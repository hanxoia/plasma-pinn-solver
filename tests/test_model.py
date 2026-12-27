from pathlib import Path

import numpy as np
import pytest
import torch

from src.equation import GRID, N, metrics
from src.model import Potential, derivative, evaluate, export, restore, tensor, train
from src.predict import predict


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    torch.set_num_threads(1)


def test_derivatives_do_not_mix_samples():
    x = tensor([.2, .5, .9]).requires_grad_(True)
    y = x**4 + 3 * x
    grad = derivative(y, x)
    torch.testing.assert_close(grad, 4*x**3 + 3)
    torch.testing.assert_close(derivative(grad, x), 12*x**2)


def test_hard_ends_prior_to_training():
    network = Potential("hard")
    torch.testing.assert_close(network(tensor([0, 1])), tensor([0, 0]), rtol=0, atol=0)


@pytest.mark.parametrize("method", ["soft", "hard"])
def test_tiny_fit_and_reload(method, tmp_path):
    network, trace, _ = train("sine", method, 7, adam=24, lbfgs=8)
    assert np.isfinite(trace).all()
    assert np.dot(trace[-1], [1, 100]) < np.dot(trace[0], [1, 100])
    folder = tmp_path / "weights"
    folder.mkdir()
    export(network, "sine", 7, folder / f"sine_{method}_7.json")
    restored = restore(tmp_path, "sine", method, 7)
    np.testing.assert_allclose(evaluate(restored, GRID), evaluate(network, GRID), rtol=1e-13)


def test_inputs_and_fd_query():
    for invalid in ([], [np.nan], [-.01], [1.01]):
        with pytest.raises(ValueError):
            predict("multi", "fd", 7, invalid, Path("."))
    v, e = predict("sine", "fd", 7, [.5, 0, 1], Path("."))
    assert v[0] > 1.0 and v[1] == v[2] == 0.0
    assert abs(e[0]) < 1e-10


def test_evaluation_counts():
    assert len(GRID) == 1025
    assert len(GRID[16:-16:16]) == N - 1
    assert len(GRID[np.arange(len(GRID)) % 16 != 0]) == 960
