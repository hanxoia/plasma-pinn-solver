"""Evaluate a published solution or a fresh set of trained weights."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from .equation import CASES, fd, interpolate
from .model import evaluate, restore
from .readout import DEFAULT_RCOND, solve_readout


def predict(case, method, seed, x, folder, *, rcond=None, precision="float64"):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not len(x) or not np.all(np.isfinite(x) & (x >= 0) & (x <= 1)):
        raise ValueError("x must be a nonempty vector within [0, 1]")
    if precision not in ("float64", "float32"):
        raise ValueError("precision must be float64 or float32")
    if method in ("refit", "random"):
        net, _ = solve_readout(folder, case, method, seed,
                               DEFAULT_RCOND if rcond is None else rcond)
    elif rcond is not None:
        raise ValueError("rcond only applies to refit or random")
    elif method == "fd":
        if precision != "float64":
            raise ValueError("The finite difference solver uses float64")
        return interpolate(*fd(case), x)
    else:
        net = restore(folder, case, method, seed)
    return evaluate(net.float() if precision == "float32" else net, x)[:2]


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="sine")
    parser.add_argument("--method", choices=["fd", "soft", "hard", "refit", "random"], default="hard")
    parser.add_argument("--rcond", type=float, help="Relative singular-value cutoff for refit/random (1e-8)")
    parser.add_argument("--precision", choices=["float32", "float64"], default="float64",
                        help="Network inference precision after fitting in float64")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--x", type=float, nargs="+", required=True)
    parser.add_argument("--folder", type=Path,
                        default=Path(__file__).resolve().parents[1] / "docs" / "results")
    args = parser.parse_args()
    try:
        phi, field = predict(args.case, args.method, args.seed, args.x, args.folder,
                             rcond=args.rcond, precision=args.precision)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["x", "phi", "electric_field"])
    writer.writerows(zip(args.x, phi, field))


if __name__ == "__main__":
    main()
