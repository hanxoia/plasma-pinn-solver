"""Train both PINNs and regenerate every numerical benchmark and figure."""

import argparse
import csv
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import scipy
import torch

from .equation import CASES, GRID, N, SEEDS, exact, fd, interpolate, metrics, relative
from .model import ADAM, LBFGS, PENALTY, ad_residual, evaluate, export, train
from .readout import readout_sweep


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fd_sweep(case):
    previous = None
    rows = []
    for n in (16, 32, 64, 128, 256):
        x, y = fd(case, n)
        error = relative(y, exact(case, x)[0])
        rows.append({"case": case, "intervals": n, "nodal_rel_l2": error,
                     "order": np.log2(previous / error) if previous else ""})
        previous = error
    return rows


def timed_fd(case):
    """Median of 9 timings, each averaging 100 assemblies and solves."""
    timers = []
    for _ in range(9):
        start = perf_counter()
        for _ in range(100):
            nodes, phi = fd(case)
        timers.append((perf_counter() - start) / 100)
    return interpolate(nodes, phi, GRID), median(timers)


def benchmark_readout(out):
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for case in CASES:
        for seed in config["seeds"]:
            rows.extend(readout_sweep(out, case, seed))
    save_csv(out / "readout.csv", rows)
    print(f"Readout audit: {len(rows)} rows")


def run(out, quick=False):
    out = Path(out)
    (out / "weights").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds, adam, lbfgs = ((7,), 20, 5) if quick else (SEEDS, ADAM, LBFGS)
    config = {
        "quick": quick, "seeds": seeds, "adam_steps": adam, "lbfgs_max_iter": lbfgs,
        "bc_penalty": PENALTY, "n_intervals": N, "n_eval": len(GRID),
        "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
        "threads": torch.get_num_threads(), "python": platform.python_version(),
        "platform": platform.system(), "dtype": "float64",
    }
    (out / "config.json").write_bytes((json.dumps(config, indent=2) + "\n").encode())

    # One untimed warm-up for lazy imports and autograd. Each fit resets its seed.
    train("sine", "soft", 0, adam=2, lbfgs=2)
    results, sweeps, curves, losses = [], [], [], []
    for case in CASES:
        sweeps.extend(fd_sweep(case))
        (phi, field), elapsed = timed_fd(case)
        results.append({"case": case, "method": "fd", "seed": "",
                        **metrics(case, phi, field), "ad_rms": "", "solve_ms": elapsed * 1e3,
                        "objective_calls": ""})
        for name, (v, e) in (("exact", exact(case, GRID)), ("fd", (phi, field))):
            curves.extend(dict(case=case, method=name, seed="", x=x, phi=y, field=z)
                          for x, y, z in zip(GRID, v, e))
        for seed in seeds:
            for method in ("soft", "hard"):
                net, history, elapsed = train(case, method, seed, adam, lbfgs)
                phi, field, charge = evaluate(net, GRID)
                export(net, case, seed, out / "weights" / f"{case}_{method}_{seed}.json")
                scores = metrics(case, phi, field)
                results.append({"case": case, "method": method, "seed": seed, **scores,
                                "ad_rms": ad_residual(case, charge), "solve_ms": elapsed * 1e3,
                                "objective_calls": len(history)})
                curves.extend(dict(case=case, method=method, seed=seed, x=x, phi=y, field=z)
                              for x, y, z in zip(GRID, phi, field))
                losses.extend(dict(case=case, method=method, seed=seed, call=i,
                                   stage="Adam" if i <= adam else "LBFGS", pde=pde, boundary=bc)
                              for i, (pde, bc) in enumerate(history, 1))
                print(f"{case:5} {method} {seed:2}  rel. L2 {scores['phi_rel_l2']:.3e}"
                      f"  time {elapsed:.3f} s", flush=True)
    save_csv(out / "metrics.csv", results)
    save_csv(out / "convergence.csv", sweeps)
    save_csv(out / "curves.csv", curves)
    save_csv(out / "training.csv", losses)
    benchmark_readout(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/full"))
    parser.add_argument("--quick", action="store_true", help="Smoke test with a reduced budget")
    parser.add_argument("--report-only", action="store_true", help="Rebuild figures from saved CSVs")
    parser.add_argument("--readout-only", action="store_true",
                        help="Repeat the readout sweep from saved weights without retraining")
    parser.add_argument("--tables-only", action="store_true", help="Only generate CSVs and weights")
    args = parser.parse_args()
    if args.report_only and (args.quick or args.tables_only or args.readout_only):
        parser.error("--report-only cannot be combined with other modes")
    if args.readout_only and args.quick:
        parser.error("--readout-only uses the seeds of an existing run")
    if args.readout_only:
        benchmark_readout(args.out)
    elif not args.report_only:
        run(args.out, args.quick)
    if not args.tables_only:
        from .report import build
        build(args.out)


if __name__ == "__main__":
    main()
