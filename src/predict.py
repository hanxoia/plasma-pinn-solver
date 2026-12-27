"""Evaluate a published solution or a fresh set of trained weights."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from .equation import CASES, fd, interpolate
from .model import evaluate, restore


def predict(case, method, seed, x, folder):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not len(x) or not np.all(np.isfinite(x) & (x >= 0) & (x <= 1)):
        raise ValueError("x must be a nonempty vector within [0, 1]")
    if method == "fd":
        return interpolate(*fd(case), x)
    return evaluate(restore(folder, case, method, seed), x)[:2]


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="sine")
    parser.add_argument("--method", choices=["fd", "soft", "hard"], default="hard")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--x", type=float, nargs="+", required=True)
    parser.add_argument("--folder", type=Path,
                        default=Path(__file__).resolve().parents[1] / "docs" / "results")
    args = parser.parse_args()
    try:
        phi, field = predict(args.case, args.method, args.seed, args.x, args.folder)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["x", "phi", "electric_field"])
    writer.writerows(zip(args.x, phi, field))


if __name__ == "__main__":
    main()
