"""Rebuild the static figures and standalone interactive viewer from tables."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .equation import CASES
from .readout import CUTOFFS, DEFAULT_RCOND

NAMES = {"exact": "Analytic", "fd": "Finite difference", "hard": "Hard PINN", "soft": "Soft PINN"}
COLORS = {"exact": "#142841", "fd": "#0c8790", "hard": "#6145c4", "soft": "#c25119"}
CASETITLE = {"sine": "Single mode", "multi": "Two modes"}
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bcc6d0", "xtick.color": "#46617a", "ytick.color": "#46617a",
    "text.color": "#142841", "axes.labelcolor": "#29435d", "axes.titlecolor": "#142841",
    "axes.titleweight": "bold", "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e5ebf0", "legend.frameon": False,
})


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def readout_records(rows, case, seeds):
    records = []
    for row in rows:
        if row["case"] == case:
            values = {k: float(v) if v else None for k, v in row.items()
                      if k not in ("case", "seed", "method")}
            records.append({"seed": int(row["seed"]), "method": row["method"], **values})
    expected = {(seed, "hard", None) for seed in seeds}
    expected.update((seed, method, cutoff) for seed in seeds
                    for method in ("random", "refit") for cutoff in CUTOFFS)
    keys = {(r["seed"], r["method"], r["rcond"]) for r in records}
    if keys != expected or len(records) != len(expected):
        raise ValueError(f"Incomplete or duplicated readout sweep for {case}")
    return records


def collect(folder):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["readout_default"] = DEFAULT_RCOND
    table = read_csv(folder / "metrics.csv")
    curves = read_csv(folder / "curves.csv")
    sweep = read_csv(folder / "convergence.csv")
    trace = read_csv(folder / "training.csv")
    readout = read_csv(folder / "readout.csv")
    cases = {}
    for case in CASES:
        details = {"sweep": [r for r in sweep if r["case"] == case], "runs": {}}
        details["readout"] = readout_records(readout, case, config["seeds"])
        for method in NAMES:
            for seed in ([""] if method in ("exact", "fd") else map(str, config["seeds"])):
                def match(row):
                    return (row["case"], row["method"], row["seed"]) == (case, method, seed)
                data = [row for row in curves if match(row)]
                if len(data) != config["n_eval"]:
                    raise ValueError("Incomplete solution grid")
                record = {k: [float(row[k]) for row in data] for k in ("phi", "field")}
                if method != "exact":
                    stats, = [row for row in table if match(row)]
                    record["scores"] = {k: float(v) for k, v in stats.items()
                                        if k not in ("method", "case", "seed") and v}
                if seed:
                    history = [row for row in trace if match(row)]
                    record["loss"] = [float(r["pde"]) + config["bc_penalty"] * float(r["boundary"])
                                      for r in history]
                details["runs"][method + seed] = record
        cases[case] = details
    return config, cases


def solution_plot(config, cases):
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 6.3), sharex="col")
    x = np.linspace(0, 1, config["n_eval"])
    seed = str(config["seeds"][0])
    for col, case in enumerate(CASES):
        runs = cases[case]["runs"]
        ax, lower = axes[:, col]
        ax.set_title(CASETITLE[case], loc="left", pad=12, fontsize=13)
        ax.set_ylabel("Potential")
        lower.set(ylabel="Absolute error", xlabel="Position x", yscale="log", xlim=(0, 1))
        for method in NAMES:
            key = method if method in ("exact", "fd") else method + seed
            y = np.asarray(runs[key]["phi"])
            opts = dict(label=NAMES[method], color=COLORS[method])
            line = {"exact": "-", "soft": "--", "hard": ":", "fd": "-."}[method]
            ax.plot(x, y, line, lw=2, **opts)
            if method != "exact":
                error = np.abs(y - runs["exact"]["phi"])
                lower.plot(x, np.maximum(error, 1e-9), lw=1.3, **opts)
    fig.subplots_adjust(top=.78, hspace=.15, wspace=.22, left=.08, right=.98, bottom=.12)
    fig.text(.01, .94, "Grounded Poisson problem", weight="bold", fontsize=19)
    fig.text(.01, .888, f"64 intervals   /   seed {seed}   /   absolute errors floored at 10⁻⁹ for display",
             color="#46617a", fontsize=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, bbox_to_anchor=(1, 1),
               loc="upper right", columnspacing=1.3)
    return fig


def training_plot(config, cases):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    seed = str(config["seeds"][0])
    for ax, case in zip(axes, CASES):
        for method in ("soft", "hard"):
            history = cases[case]["runs"][method + seed]["loss"]
            ax.semilogy(range(1, len(history) + 1), history, lw=1.3,
                        color=COLORS[method], label=NAMES[method])
        ax.axvline(config["adam_steps"], ls="--", color="#65748d", lw=1, label="Adam ends")
        ax.set(xlabel="Objective evaluations", ylabel="Training loss")
        ax.set_title(CASETITLE[case] + f"   /   seed {seed}", pad=12, loc="left")
    axes[0].legend(fontsize=9)
    ax = axes[-1]
    for case, color in zip(CASES, ["#2a5879", COLORS["fd"]]):
        rows = cases[case]["sweep"]
        n = np.array([int(r["intervals"]) for r in rows])
        values = np.array([float(r["nodal_rel_l2"]) for r in rows])
        ax.loglog(n, values, "o-", color=color, label=CASETITLE[case])
    ax.loglog(n, .35 / n**2, "--", color="#65748d", label="Slope −2")
    ax.set_xticks(n, labels=n)
    ax.minorticks_off()
    ax.set(xlabel="Intervals", ylabel="Nodal relative L2 error")
    ax.set_title("Finite difference convergence", loc="left", pad=12)
    ax.legend(fontsize=9)
    fig.tight_layout(pad=1.3)
    return fig


def readout_plot(config, cases):
    """Compare precision and output-weight magnitude on the harder source."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    rows = cases["multi"]["readout"]
    x = np.arange(len(CUTOFFS))
    columns = (("field_rel_l2", "Electric field  /  float64"),
               ("field32_rel_l2", "Electric field  /  float32"),
               ("coefficient_l2", "Readout size"))
    for ax, (metric, title) in zip(axes, columns):
        base = np.median([r[metric] for r in rows if r["method"] == "hard"])
        ax.axhline(base, ls="--", color=COLORS["hard"], lw=1.8, label="Hard PINN")
        for method, label, color in (("refit", "Trained + LS", COLORS["fd"]),
                                     ("random", "Random + LS", COLORS["soft"])):
            medians = [np.median([r[metric] for r in rows if r["method"] == method
                                  and r["rcond"] == c]) for c in CUTOFFS]
            ax.plot(x, medians, "o-", lw=2, color=color, label=label)
        ax.set_xticks(x, labels=[f"1e{int(np.log10(c))}" for c in CUTOFFS])
        ax.set(yscale="log", xlabel="Relative cutoff",
               ylabel="Coefficient L2 norm" if metric == "coefficient_l2" else "Relative L2 error")
        ax.set_title(title, pad=10, loc="left")
        ax.minorticks_off()
    lo, hi = zip(*(ax.get_ylim() for ax in axes[:2]))
    for ax in axes[:2]:
        ax.set_ylim(min(lo), max(hi))
    fig.subplots_adjust(top=.72, wspace=.35, left=.07, right=.99, bottom=.15)
    fig.text(.01, .90, "Does the readout survive a precision change?", weight="bold", fontsize=17)
    fig.text(.01, .83, f"Two modes   /   {len(config['seeds'])} seed(s), medians   /   Least squares (LS) in float64, then inference in both precisions",
             color="#46617a", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, bbox_to_anchor=(1, .99),
               loc="upper right", columnspacing=1.3)
    return fig


def build(folder):
    config, cases = collect(folder)
    for name, plot in (("comparison", solution_plot), ("convergence", training_plot),
                       ("readout", readout_plot)):
        figure = plot(config, cases)
        figure.savefig(folder / (name + ".png"), bbox_inches="tight", dpi=160)
        plt.close(figure)
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    for case in cases.values():
        for record in case["runs"].values():
            for key in ("phi", "field"):
                record[key] = [float(f"{v:.13g}") for v in record[key][::4]]
            record.pop("loss", None)
    payload = json.dumps({"config": config, "cases": cases}, separators=(",", ":"), allow_nan=False)
    html = template.replace("{{PAYLOAD}}", payload.replace("<", r"\u003c"))
    docs = Path(__file__).resolve().parents[1] / "docs"
    dest = docs if folder.resolve() == docs / "results" else folder
    (dest / "index.html").write_bytes(html.encode("utf-8"))
