"""Reconstruct independent pilot contrasts and repeat the follow-up sample-size search."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.special import stdtrit

DATA = Path(__file__).resolve().parent / "followup_power"
MARGINS = np.array([0., 0., 0., -0.5, 0., 0., 0.])
SCENARIOS = ("observed", "conservative")
ENDS = (2, 4, 7)  # H12, H13, full allocation rule


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read_json(name: str) -> dict:
    return json.loads((DATA / name).read_bytes())


def pilot(design: dict) -> tuple[dict, dict]:
    """Rebuild fixed-quota contrasts and the original allocation inputs from counts."""
    for key, filename in (("aggregate_sha256", "pilot_queues.npz"),
                          ("contrasts_sha256", "planning_inputs.npz")):
        check(hashlib.sha256((DATA / filename).read_bytes()).hexdigest() == design[key],
              f"Measurement digest differs for {filename}")
    with np.load(DATA / "pilot_queues.npz", allow_pickle=False) as q:
        check(set(q.files) == {"new", "persistent"}, "Unexpected pilot fields")
        new, persistent = (q[k].astype(np.int64) for k in ("new", "persistent"))
    check(design["methods"] == ["D", "U", "P", "DU", "DP"]
          and new.shape == persistent.shape == (2, 40, 20, 5), "Unexpected pilot dimensions")
    check(design["sources"] == ["COCO", "OI"] and len(set(design["paths"])) == 20
          and design["groups_per_block"] == 50 and design["pilot_groups_per_source"] == 2000
          and design["quota"] == 10 and design["messages"] == 2, "Unexpected sampling design")
    caught = new + persistent
    check(np.all(new >= 0) and np.all(persistent >= 0) and np.all(caught <= design["quota"]),
          "Invalid counts")
    # A 50-group block contains 2,000 requests. Rates use a denominator of 1,000.
    d, u, p, du, dp = np.moveaxis(caught.sum(axis=2) / 2, -1, 0)
    first = new.sum(axis=2) / 2
    pers = persistent.sum(axis=2) / 2
    x = np.stack([du - d, du - u, first[..., 3] - first[..., 0],
                  pers[..., 3] - pers[..., 0]], axis=-1)
    check(np.array_equal(x[..., 0], x[..., 2] + x[..., 3]), "Inconsistent failure decomposition")
    contrasts = dict(zip(design["sources"], x, strict=True))
    with np.load(DATA / "planning_inputs.npz", allow_pickle=False) as ref:
        check(set(contrasts) == set(ref.files), "Missing pilot matrix")
        for key, calc in contrasts.items():
            check(np.array_equal(calc, ref[key]), f"Contrast mismatch {key}")

    # On these pilot blocks the four extra allocation inputs reduce exactly to
    # DU-DP, DU-DP, DU-D and DU-P. Identical inequalities need only one check.
    extra = np.stack([du - dp, du - d, du - p], axis=-1)
    allocation = dict(zip(design["sources"], extra, strict=True))
    return contrasts, allocation


def planning_scenarios(contrasts: np.ndarray, allocation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    observed = np.column_stack((contrasts, allocation))
    mean = observed.mean(axis=0)
    stress = mean - 0.25 * np.maximum(mean, 0) + 1.25 * (observed - mean)
    # The H12 total preserves the H13 decomposition. The allocation rule also
    # checks a separately transformed total in column 5 (zero-based).
    stress[:, 0] = stress[:, 2] + stress[:, 3]
    return observed, stress


def direct_passes(x: np.ndarray, idx: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """An independent slow check explicitly expands the sampled blocks in batches."""
    reps, blocks = idx.shape
    critical = float(stdtrit(blocks - 1, 0.975)) / math.sqrt(blocks)
    passed = np.zeros((reps, 3), dtype=bool)
    for begin in range(0, reps, 500):
        slots = slice(begin, begin + 500)
        sample = x[idx[slots]]
        lower = sample.mean(axis=1) - critical * sample.std(axis=1, ddof=1)
        ok = usable & (np.ptp(sample, axis=1) > 0) & (lower > MARGINS)
        for h, end in enumerate(ENDS):
            passed[slots, h] = ok[:, :end].all(axis=1)
    return passed


def weighted_passes(x: np.ndarray, idx: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Compute paired means and sample variances using block multiplicities."""
    reps, b = idx.shape
    offset = np.arange(reps, dtype=np.int64)[:, None] * len(x)
    counts = np.bincount((idx + offset).ravel(), minlength=reps*len(x))
    weights = counts.reshape(reps, len(x)).astype(np.float64)
    center = x.mean(axis=0)
    residuals = x - center
    sums = np.einsum("ij,jk->ik", weights, residuals)
    squares = np.einsum("ij,jk->ik", weights, residuals**2)
    ss = squares - sums**2/b
    # Constant samples are ineligible. Undo cancellation for nearly constant samples.
    suspect = (ss <= 64*np.finfo(float).eps*squares) & usable
    for row, col in zip(*np.nonzero(suspect)):
        sample = x[idx[row], col]
        ss[row, col] = sample.var(ddof=1)*(b-1) if np.ptp(sample) > 0 else 0.0
    se = np.sqrt(np.maximum(ss, 0.0) / ((b-1)*b))
    lo = center + sums/b - stdtrit(b-1, 0.975)*se
    valid = usable & (ss > 0.0) & (lo > MARGINS)
    return np.column_stack([valid[:, :end].all(axis=1) for end in ENDS])


def wilson_lower(k: int, n: int) -> float:
    """Lower endpoint of the two-sided 95% Wilson interval for Monte Carlo success."""
    z = 1.959963984540054
    return (k + z*z/2 - z*math.sqrt(k*(1-k/n) + z*z/4)) / (n+z*z)


def simulate(design: dict, contrasts: dict, allocation: dict, direct: bool) -> tuple[list[dict], dict]:
    reps = design["replicates"]
    sizes = design["candidates"]
    capacity = design["capacity"]
    families = design["families"]
    grid, choices = [], []
    scenarios = [planning_scenarios(contrasts[source], allocation[source]) for source in design["sources"]]
    source_passes = direct_passes if direct else weighted_passes
    check(sizes == [2000, 4000, 8000, 12000, 16000] and reps == 10000
          and design["seed"] == 20261219 and design["min_wilson"] == 0.8
          and families == ["H12", "H13"], "Unexpected planning parameters")
    for i, nc in enumerate(sizes):
        for j, no in enumerate(sizes):
            needed = (nc+no)*capacity["pilot_bytes"]*capacity["multiplier"]/4000 + capacity["extra_bytes"]
            check(nc <= capacity["inventory"]["COCO"] and no <= capacity["inventory"]["OI"]
                  and needed <= capacity["free_bytes"], f"Pair unavailable {nc}, {no}")
            joint = np.ones((2, reps, 3), dtype=bool)
            for sid, n in enumerate((nc, no)):
                seed = np.random.SeedSequence([design["seed"], i, j, sid])
                rng = np.random.Generator(np.random.PCG64(seed))
                # Generate one index matrix per source and pair, shared by both scenarios.
                idx = rng.integers(0, 40, size=(reps, n // design["groups_per_block"]), dtype=np.int64)
                key = f"{i}_{j}_{sid}"
                actual = hashlib.sha256(idx.astype(np.uint8).tobytes()).hexdigest()
                check(actual == design["draw_sha256"][key], f"Draw sequence differs for {key}")
                usable = np.ptp(scenarios[sid][0], axis=0) > 0
                for k, x in enumerate(scenarios[sid]):
                    joint[k] &= source_passes(x, idx, usable)
            qualifies = np.ones(3, dtype=bool)
            for k, scenario in enumerate(SCENARIOS):
                row = dict(n_coco=nc, n_oi=no, scenario=scenario, feasible=True, exclusion="")
                for h, label in enumerate(families):
                    count = int(joint[k, :, h].sum())
                    lower = wilson_lower(count, reps)
                    row[label + "_count"] = count
                    row[label + "_power"] = count/reps
                    row[label + "_lower"] = lower
                    qualifies[h] &= lower >= design["min_wilson"]
                full = wilson_lower(int(joint[k, :, -1].sum()), reps) >= design["min_wilson"]
                row["full_design_qualifies"] = full
                qualifies[-1] &= full
                grid.append(row)
            length = int(np.logical_and.accumulate(qualifies).sum())
            if length:
                choices.append((-length, nc + no, nc))
    check(bool(choices), "No candidate retained a powered family")
    negative, total, nc = min(choices)
    check(-negative == len(ENDS), "No candidate met all original allocation conditions")
    selection = dict(selection_basis="full_prespecified_design", reported_families=families,
                     eligible_pairs=len(grid)//2,
                     fixture=False, n_coco=nc, n_oi=total-nc, reason="POWERED",
                     seed=design["seed"], simulations_per_scenario=reps)
    return grid, selection


def verify(grid: list[dict], selection: dict) -> float:
    with (DATA / "power_grid.csv").open(encoding="utf-8-sig", newline="") as f:
        reference = list(csv.DictReader(f))
    check(len(grid) == len(reference) == 50, "Incomplete power grid")
    max_error = 0.0
    for row, ref in zip(grid, reference, strict=True):
        check(set(row) == set(ref), "Power table schema changed")
        for key, value in row.items():
            if key.endswith(("_power", "_lower")):
                error = abs(value - float(ref[key]))
                check(error <= 1e-12, f"Power table differs at {key} in {row}")
                max_error = max(max_error, error)
            else:
                check(str(value) == ref[key], f"Power count or parameter differs at {key} in {row}")
    check(selection == read_json("decision.json"), "Sample-size decision differs")
    return max_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New or empty results directory")
    parser.add_argument("--direct", action="store_true",
                        help="Use slower explicit resampling to check the multiplicity calculation")
    args = parser.parse_args()
    output = args.out
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Output directory must be new or empty")
    design = read_json("design.json")
    contrasts, allocation = pilot(design)
    grid, selection = simulate(design, contrasts, allocation, args.direct)
    error = verify(grid, selection)
    summary = dict(match=True, engine="direct" if args.direct else "weighted",
                   pilot_queues=len(contrasts)*40*20, pilot_matrices=len(contrasts), grid_rows=len(grid),
                   draw_hashes_checked=2*selection["eligible_pairs"], counts_checked=len(grid)*len(design["families"]),
                   allocation_flags_checked=len(grid),
                   maximum_absolute_error=error, selection=selection,
                   python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "planning_inputs.npz", **contrasts)
    with (output / "power_grid.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid[0]))
        writer.writeheader()
        writer.writerows(grid)
    for name, obj in (("decision", selection), ("verification", summary)):
        (output / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
