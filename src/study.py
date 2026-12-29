"""Forward verification, variable coefficients and noisy 2D inverse problems."""
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from . import equation
from .inverse import audit, l_error, spectrum


def tables(steps=500):
    line = []
    for case in equation.CASES:
        grid = equation.GRID
        ref = equation.exact(case, grid)
        for method, n in (("fd", 64), ("fd", 256), ("fd", 512), ("sine", 64)):
            if method == "sine":
                phi, field = spectrum(equation.source(case, np.arange(1, n)/n), grid)
            else:
                phi, field = equation.interpolate(*equation.fd(case, n), grid)
            line.append(dict(case=case, method=method, points=n-1,
                             phi=equation.relative(phi, ref[0]),
                             field=equation.relative(field, ref[1])))
    notch = [dict(intervals=n, phi=l_error(n)) for n in (16, 32, 64, 128)]
    with threadpool_limits(limits=1):
        trials, maps = audit(steps=steps)
    groups = defaultdict(list)
    for row in trials:
        key = row["family"], row["noise"], row["sensors"], row["method"]
        groups[key].append(row)
    inverse = []
    for (family, noise, sensors, method), rows in groups.items():
        scores = {k: np.median([row[k] for row in rows])
                  for k in ("rho", "p90", "phi", "field", "floor", "rank")}
        inverse.append(dict(family=family, noise=noise, sensors=sensors,
                            method=method, **scores))
    return dict(line=line, notch=notch, inverse=inverse, trials=trials, maps=maps)


if __name__ == "__main__":
    from .export import run
    run(tables)
