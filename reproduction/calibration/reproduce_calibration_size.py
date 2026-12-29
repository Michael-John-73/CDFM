"""Post hoc study of calibration size on fixed development groups."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

# A single BLAS thread standardizes the timing of the small linear solves.
for library in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[library] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import gru
import refit

HERE = ROOT / "calibration_size"
CFG = json.loads((HERE / "design.json").read_text(encoding="utf8"))
SIZE = CFG["n_calibration_groups"]
GRID = (20, 10, 100)
N = CFG["checks"]
CELLS = [(m, n) for m in CFG["methods"] for n in CFG["sizes"]]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rng(seed_name):
    return np.random.Generator(np.random.PCG64(CFG[seed_name]))


def write_csv(file, rows):
    with file.open("w", encoding="utf8", newline="") as f:
        output = csv.DictWriter(f, list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def by_group(values):
    """Keep all ten paths and both messages of each original in one row."""
    return values.reshape(20, 10, 50, 2).transpose(0, 2, 1, 3).reshape(SIZE, 20)


def prepare():
    """Calculate fixed S and U raw forecasts, using no final-test arrays."""
    check(tuple(CFG["paths"]) == refit.PATHS and SIZE == 1000 and N == 10, "Study design changed")
    with np.load(ROOT / "data/development.npz", allow_pickle=False) as z:
        cal = {k: z[k] for k in ("cal_start", "cal_recurrent", "cal_outcome", "cal_previous")}
    with np.load(ROOT / "data/selection.npz", allow_pickle=False) as z:
        dev = {k: z[k] for k in ("start", "outcome", "margins", "priority")}
    for name, y in (("calibration", cal["cal_outcome"]), ("selection", dev["outcome"])):
        check(y.shape == GRID and np.isin(y, (0, 1)).all(), name + " labels")
    check(dev["priority"].shape == GRID and
          np.array_equal(np.sort(dev["priority"], axis=-1), np.broadcast_to(np.arange(100), GRID)),
          "Evaluation tie order")
    check(cal["cal_start"].shape == dev["start"].shape == (20, 100, 29), "Starting states")
    check(dev["margins"].shape == GRID + (7,), "Selection margins")
    cal_x, cal_y = refit._columns(cal, "cal")
    result = {}
    with np.load(ROOT / "data/models.npz", allow_pickle=False) as models:
        # Both models use the same seed-11 feature. Reconstruct the selection
        # input in exactly the order of refit._design for these two models.
        seed = refit._forward(gru.infer, models, dev["start"], "GRU11")
        paths = cal_x.reshape(*GRID, 78)[0, :, 0, :19]
        x = np.concatenate((np.broadcast_to(paths[:, None], GRID + (19,)),
                            np.broadcast_to(dev["start"][:, None], GRID + (29,)),
                            seed[..., None], dev["margins"]), axis=-1)
        for name, width in (("S", 49), ("U", 56)):
            weights = {k: models[name + "_" + k] for k in ("beta", "mu", "sd")}
            train_p = refit._score(refit._design(cal_x, name), weights)
            eval_p = refit._score(x[..., :width].reshape(-1, width), weights)
            check(np.isfinite(train_p).all() and np.isfinite(eval_p).all(), name + " raw score")
            result[name] = (by_group(train_p), refit._logit(eval_p).reshape(GRID))
    return result, by_group(cal_y), dev["outcome"].astype(np.float64), dev["priority"]


def apply_pair(pair, logits, priority):
    a, b = pair
    check(np.isfinite(pair).all() and b > 0, "Invalid calibration coefficients")
    q = refit._sigmoid(a + b * logits)
    keep = np.lexsort((priority, -q), axis=-1)[..., :N]
    boundary = np.take_along_axis(q, keep[..., -1:], axis=-1).mean()
    return q, np.sort(keep, axis=-1), boundary


def calibrate(data, indices, name):
    models, cal_y, _, _ = data
    return refit._calibrate(models[name][0][indices].ravel(), cal_y[indices].ravel())


def metric_row(data, indices, name, pair, reference, mode, rep):
    models, _, y, priority = data
    q, chosen, cutoff = apply_pair(pair, models[name][1], priority)
    changed = np.any(chosen != reference, axis=-1)
    residual = np.square(q - y)
    # This diagnostic refit estimates reliability on the evaluation split.
    # Its coefficients are never applied to the forecasts or selections.
    slope = refit._calibrate(q.ravel(), y.ravel())[1]
    return dict(method=name, scheme=mode, groups=len(indices), rep=rep,
                intercept=pair[0], coefficient=pair[1], eval_slope=slope,
                brier=residual.mean(), short_brier=residual[:, :6].mean(),
                long_brier=residual[:, 6:].mean(), mean_cutoff=cutoff,
                queues=changed.size, changed=int(changed.sum()))


def sensitivity(data):
    reference = {}
    targets = refit._target_cal(ROOT)
    rows = []
    for name in CFG["methods"]:
        ids = np.arange(SIZE)
        pair = calibrate(data, ids, name)
        refit._error(pair, targets[name], 1e-8, "Full calibration " + name)
        reference[name] = apply_pair(pair, data[0][name][1], data[3])[1]
        rows.append(metric_row(data, ids, name, pair, reference[name], "full", 0))
    for mode, key in [("subset", "permutation_seed"), ("bootstrap", "bootstrap_seed")]:
        gen = rng(key)
        for rep in range(1, CFG["replicates"] + 1):
            draw = gen.permutation(SIZE) if mode == "subset" else gen.integers(0, SIZE, SIZE)
            for name, n in CELLS:
                if mode == "subset" and n == SIZE:
                    continue  # The complete set contributes a single fixed reference.
                ids = draw[:n]
                pair = calibrate(data, ids, name)
                rows.append(metric_row(data, ids, name, pair, reference[name], mode, rep))
    return rows


def summarize(rows):
    result = []
    measures = ("intercept", "coefficient", "eval_slope", "brier",
                "short_brier", "long_brier", "mean_cutoff")
    for name, n in CELLS:
        for mode in ("full", "subset", "bootstrap"):
            group = [r for r in rows if (r["method"], r["groups"], r["scheme"]) == (name, n, mode)]
            if not group:
                continue
            row = dict(method=name, scheme=mode, groups=n, fits=len(group),
                       queue_comparisons=sum(r["queues"] for r in group),
                       changed=sum(r["changed"] for r in group))
            for metric in measures:
                values = np.array([r[metric] for r in group])
                check(np.isfinite(values).all(), metric)
                for suffix, v in zip(("p025", "median", "p975"), np.quantile(values, [.025, .5, .975])):
                    row[metric + "_" + suffix] = v
                row[metric + "_sd"] = np.std(values, ddof=1) if len(values) > 1 else ""
            result.append(row)
    return result

def schedule():
    gen = rng("timing_seed")
    for trial in range(1 - CFG["warmup_rounds"], CFG["timing_rounds"] + 1):
        draw = gen.permutation(SIZE)
        for order, idx in enumerate(gen.permutation(len(CELLS)), 1):
            name, n = CELLS[idx]
            yield trial, order, name, n, draw[:n]


def benchmark(data):
    """Time only the unchanged two-parameter solver on prepared CPU vectors."""
    models, cal_y, _, _ = data
    rows = []
    for trial, order, name, n, indices in schedule():
        p = models[name][0][indices].ravel()
        y = cal_y[indices].ravel()
        start = perf_counter_ns()
        pair = refit._calibrate(p, y)
        elapsed = perf_counter_ns() - start
        check(np.isfinite(pair).all() and pair[1] > 0 and elapsed > 0, "Benchmark fit")
        if trial > 0:
            rows.append(dict(trial=trial, order=order, method=name, groups=n, elapsed_ns=elapsed))
    return rows


def timing_stats(rows):
    expected = [(trial, order, name, n) for trial, order, name, n, _ in schedule() if trial > 0]
    actual = [(int(r["trial"]), int(r["order"]), r["method"], int(r["groups"])) for r in rows]
    check(actual == expected, "Timing design or measured rows differ")
    samples = {cell: [] for cell in CELLS}
    for r in rows:
        value = int(r["elapsed_ns"])
        check(value > 0, "Nonpositive timing")
        samples[r["method"], int(r["groups"])].append(value / 1e6)
    result = []
    for (name, n), ms in samples.items():
        q1, median, q3 = np.quantile(ms, [.25, .5, .75])
        ratios = np.array(samples[name, SIZE]) / np.array(ms)
        result.append(dict(method=name, groups=n, measured=len(ms), q1_ms=q1, median_ms=median,
                           q3_ms=q3, median_full_over_size=np.median(ratios)))
    return result


def verify_summary(rows):
    with (HERE / "expected_summary.csv").open(encoding="utf8", newline="") as f:
        archived = list(csv.DictReader(f))
    check(len(archived) == len(rows) == 12, "Sensitivity grid")
    for target, actual in zip(archived, rows):
        check(target.keys() == actual.keys(), "Sensitivity columns")
        for key, v in actual.items():
            if isinstance(v, (str, int)):
                good = str(v) == target[key]
            else:
                # Recomputed float32 GRU outputs on other CPUs can differ in the last digits.
                good = np.isclose(float(target[key]), v, rtol=0, atol=1e-6)
            check(good, f"{target['method']} {target['groups']} {target['scheme']} {key}: "
                  f"got {v}, expected {target[key]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true", help="Also time the local CPU solver.")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    check(not any(out.iterdir()), f"Output directory must be empty: {out}")
    data = prepare()
    if args.benchmark:
        local = benchmark(data)
        write_csv(out / "local_times.csv", local)
        write_csv(out / "local_timing_summary.csv", timing_stats(local))
    with (HERE / "measured_times.csv").open(encoding="utf8", newline="") as f:
        timings = list(csv.DictReader(f))
    write_csv(out / "timing_summary.csv", timing_stats(timings))
    rows = sensitivity(data)
    summary = summarize(rows)
    write_csv(out / "fits.csv", rows)
    write_csv(out / "summary.csv", summary)
    verify_summary(summary)
    report = dict(status="MATCH", python=platform.python_version(), numpy=np.__version__,
                  design_sha256=hashlib.sha256((HERE / "design.json").read_bytes()).hexdigest(),
                  fits=len(rows), repeated_fits=len(rows)-2, recorded_times=len(timings),
                  local_times=len(timings) if args.benchmark else 0,
                  changed_queues=sum(row["changed"] for row in rows),
                  evaluation_groups=CFG["n_evaluation_groups"], final_test_rows_used=0)
    info = json.dumps(report, indent=2)
    (out / "report.json").write_text(info + "\n", encoding="utf8")
    print(info)


if __name__ == "__main__":
    main()
