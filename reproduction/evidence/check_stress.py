"""Verify the post hoc sensitivity summaries using only Python's standard library."""
import csv
from pathlib import Path
from statistics import mean, median, stdev
from math import sqrt

BASE = Path(__file__).resolve().parent
DATASETS = ("COCO", "OI")
METHODS = ("S", "U", "B3_MEAN", "PRE_7", "BIT_DIFF", "PRE_29")


def read(name):
    with (BASE / name).open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def equal(observed, expected, context):
    check(abs(float(observed) - expected) <= 1e-10, context)


def index(name, fields):
    rows = read(name)
    keyed = {tuple(row[f] for f in fields): row for row in rows}
    check(len(keyed) == len(rows), f"Duplicate rows in {name}")
    return keyed


def verify_blocks():
    rows = index("stress_original_blocks.csv", ("dataset", "method", "block"))
    intervals = index("stress_intervals.csv", ("dataset", "comparator", "endpoint"))
    check(len(rows) == 480 and len(intervals) == 12, "Original block grid")
    quota = index("quota.csv", ("dataset", "method")) if (BASE / "quota.csv").is_file() else None
    for d in DATASETS:
        for m in METHODS:
            records = [rows[d, m, str(i)] for i in range(1, 41)]
            for r in records:
                total = int(r["caught"])
                check(0 <= int(r["new"]) <= total <= 200, (d, m, "count bounds"))
                check(int(r["persistent"]) + int(r["new"]) == total, (d, m, "strata"))
            if quota is not None:
                check(sum(int(r["caught"]) for r in records) == int(quota[d, m]["caught"]), (d, m, "quota"))
        for m in ("S", "BIT_DIFF"):
            for outcome in ("caught", "persistent", "new"):
                rec = intervals[d, m, outcome]
                delta = [int(rows[d, "U", str(i)][outcome]) - int(rows[d, m, str(i)][outcome])
                         for i in range(1, 41)]
                check(int(rec["blocks"]) == 40 and sum(delta) == int(rec["difference_count"]), (d, m, outcome))
                center = mean(delta) / 2
                half = 2.022690920036761 * stdev(delta) / (2 * sqrt(40))
                for key, expected in (("lower", center-half), ("upper", center+half), ("delta_per_1000", center)):
                    equal(rec[key], expected, (d, m, outcome, key))


def verify_queues():
    scores = index("stress_queues.csv", ("dataset", "draw"))
    summaries = index("stress_queue_summary.csv", ("dataset", "metric", "method"))
    check(len(scores) == 200 and len(summaries) == 22, "Repartitioning grid")
    for d in DATASETS:
        for method in METHODS:
            v = [int(scores[d, str(i)][method]) for i in range(1, 101)]
            check(min(v) >= 0 and max(v) <= 8000, (d, method, "out of range"))
            for metric in ("caught", "U_minus_method"):
                if metric == "U_minus_method" and method == "U":
                    continue
                row = summaries[d, metric, method]
                if metric == "U_minus_method":
                    v = [int(scores[d, str(i)]["U"]) - val for i, val in enumerate(v, 1)]
                    for field, count in (("u_higher", sum(x > 0 for x in v)), ("tied", v.count(0)),
                                         ("u_lower", sum(x < 0 for x in v))):
                        equal(row[field], count, (d, method, field))
                for field, op in (("mean", mean), ("minimum", min), ("maximum", max), ("sd", stdev),
                                  ("median", median)):
                    equal(row[field], op(v), (d, method, metric, field))


def main():
    verify_blocks()
    verify_queues()
    print("Verified 12 original-block intervals and 200 queue assignments.")


if __name__ == "__main__":
    main()
