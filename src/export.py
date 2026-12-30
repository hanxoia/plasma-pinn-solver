"""Write interoperable CSVs and an offline study page from the same records."""

import argparse
import csv
import json
from pathlib import Path



def publish(data, out, template_name="study.html", hidden=()):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    preview = {}
    for name, rows in data.items():
        if hasattr(rows, "to_dict"):
            rows = rows.to_dict("records")
        if not rows or not name.isidentifier():
            raise ValueError("Expected a named, non-empty result table")
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        if name not in hidden and name not in ("trials",):
            preview[name] = rows
    payload = json.dumps(preview, default=lambda v: v.item(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name(template_name).read_text(encoding="utf-8")
    html = template.replace("@@TABLES@@", payload.replace("<", "\\u003c"))
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")


def run(make_tables):
    parser = argparse.ArgumentParser(description=make_tables.__module__)
    parser.add_argument("--out", default="build/study", type=Path)
    args = parser.parse_args()
    publish(make_tables(), args.out)
    print(f"Saved {args.out / 'index.html'} and CSV tables.")


def verify_table(reference, actual):
    """Match ordered identifiers exactly and tolerate floating-point roundoff."""
    import math
    def match(key, a, b):
        try:
            left, right = float(a), float(b)
        except ValueError:
            return a == b
        # Different BLAS implementations can shift the last few CG steps.
        if key in ("steps", "iterations"):
            tolerance = .01 if key == "steps" else .02
            return math.isclose(left, right, rel_tol=tolerance, abs_tol=1)
        if key == "residual":
            return 0 <= right <= 1e-8
        if key in ("worst", "relative"):
            return 0 <= right < 1e-6 and abs(left - right) < 2e-7
        return math.isclose(left, right, abs_tol=1e-8, rel_tol=1e-6)

    with reference.open(encoding="utf8") as f, actual.open(encoding="utf8") as g:
        expected, actual_rows = csv.reader(f), csv.reader(g)
        keys = next(expected)
        if next(actual_rows, None) != keys:
            raise ValueError("Changed columns")
        for n, (old, new) in enumerate(zip(expected, actual_rows, strict=True), 2):
            if not all(match(*triple) for triple in zip(keys, old, new, strict=True)):
                raise ValueError(f"Mismatch in {reference.name} row {n} expected {old}, got {new}")


def transfer(make_tables, hidden):
    parser = argparse.ArgumentParser(description="Reproduce the transfer experiment")
    parser.add_argument("--out", type=Path, default=Path("build/transfer"))
    parser.add_argument("--check", action="store_true", help="Check against committed CSV files")
    args = parser.parse_args()
    reference = Path(__file__).resolve().parents[1] / "docs/transfer"
    if args.check and args.out.resolve() == reference:
        parser.error("Choose a separate output folder for independent checks")
    data = make_tables()
    publish(data, args.out, "transfer.html", hidden)
    if args.check:
        if set(data) != {p.stem for p in reference.glob("*.csv")}:
            raise ValueError("Changed set of result tables")
        for name in data:
            verify_table(reference / (name + ".csv"), args.out / (name + ".csv"))
    print(f"Generated {len(data)} result tables and {args.out / 'index.html'}")
