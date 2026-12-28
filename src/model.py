"""CPU PyTorch PINNs with exact or penalised zero Dirichlet conditions."""

import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .equation import GRID, N, source

WIDTH = 32
PENALTY = 100.0
ADAM = 600
LBFGS = 220


class Potential(nn.Module):
    def __init__(self, method):
        super().__init__()
        if method not in ("soft", "hard"):
            raise ValueError("Expected soft or hard")
        self.method = method
        self.net = nn.Sequential(
            nn.Linear(1, WIDTH), nn.Tanh(),
            nn.Linear(WIDTH, WIDTH), nn.Tanh(),
            nn.Linear(WIDTH, WIDTH), nn.Tanh(),
            nn.Linear(WIDTH, 1),
        ).double()

    def forward(self, x):
        raw = self.net(2 * x - 1)
        return x * (1 - x) * raw if self.method == "hard" else raw

    def grounded_basis(self, x):
        """Columns multiplying the last layer's weights and bias."""
        if self.method != "hard":
            raise ValueError("A grounded basis requires a hard PINN")
        hidden = self.net[:-1](2 * x - 1)
        return x * (1 - x) * torch.cat((hidden, torch.ones_like(x)), dim=1)

    def with_readout(self, coefficients):
        updated = deepcopy(self)
        head = updated.net[-1]
        with torch.no_grad():
            head.weight.copy_(torch.as_tensor(coefficients[:-1]).reshape(1, -1))
            head.bias.copy_(torch.as_tensor(coefficients[-1:]))
        return updated.eval()

    def readout_norm(self):
        return float(torch.linalg.vector_norm(nn.utils.parameters_to_vector(
            self.net[-1].parameters())).detach())


def derivative(y, x):
    # Samples are independent, so the gradient of the sum gives per-sample slopes.
    return torch.autograd.grad(y.sum(), x, create_graph=True)[0]


def tensor(x):
    return torch.tensor(x, dtype=torch.float64).reshape(-1, 1)


def objective(model, x, rho):
    first = derivative(model(x), x)
    residual = -derivative(first, x) - rho
    pde = residual.square().mean()
    boundary = model(tensor([0.0, 1.0])).square().mean()
    return pde, boundary


def train(case, method, seed, adam=ADAM, lbfgs=LBFGS):
    torch.manual_seed(seed)
    start = perf_counter()
    model = Potential(method)
    coords = np.linspace(0, 1, N + 1)[1:-1]
    x = tensor(coords).requires_grad_(True)
    rho = tensor(source(case, coords))
    history = []
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    def closure():
        optimizer.zero_grad(set_to_none=True)
        x.grad = None
        pde, bc = objective(model, x, rho)
        total = pde + PENALTY * bc
        if not torch.isfinite(total):
            raise ArithmeticError(f"Nonfinite loss for {case}, {method}, seed {seed}")
        total.backward()
        history.append([float(pde.detach()), float(bc.detach())])
        return total

    for _ in range(adam):
        closure()
        optimizer.step()
    if lbfgs:
        optimizer = torch.optim.LBFGS(
            model.parameters(), max_iter=lbfgs, history_size=30, line_search_fn="strong_wolfe",
            tolerance_grad=1e-10, tolerance_change=1e-13,
        )
        optimizer.step(closure)
    elapsed = perf_counter() - start
    return model.eval(), np.asarray(history), elapsed


def evaluate(model, x):
    query = tensor(x).to(dtype=next(model.parameters()).dtype).requires_grad_(True)
    potential = model(query)
    field = -derivative(potential, query)
    charge = derivative(field, query)
    return tuple(y.detach().numpy().ravel() for y in (potential, field, charge))


def ad_residual(case, charge):
    # Exclude all collocation points and boundaries. 960 untrained coordinates.
    remaining = np.arange(len(GRID)) % ((len(GRID) - 1) // N) != 0
    return float(np.sqrt(np.mean((charge[remaining] - source(case, GRID[remaining]))**2)))


def export(model, case, seed, path):
    payload = {"case": case, "method": model.method, "seed": seed,
               "parameters": {k: v.tolist() for k, v in model.state_dict().items()}}
    Path(path).write_bytes(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode())


def restore(folder, case, method, seed):
    path = Path(folder) / "weights" / f"{case}_{method}_{seed}.json"
    obj = json.loads(path.read_text(encoding="utf-8"))
    if (obj["case"], obj["method"], obj["seed"]) != (case, method, seed):
        raise ValueError("Checkpoint metadata mismatch")
    model = Potential(method)
    state = {k: torch.tensor(v, dtype=torch.float64) for k, v in obj["parameters"].items()}
    model.load_state_dict(state, strict=True)
    return model.eval()
