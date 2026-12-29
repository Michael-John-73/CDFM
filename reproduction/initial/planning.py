"""Reconstruct sample-size planning from the 40 by 16 pilot contrast matrix.

The pilot precedes the independent test. Its two held-out panels are development
proxies. Each simulation draws whole paired rows. The external cohort has its
own draw stream shared between the unchanged and conservative scenarios.
The inventory records eligible COCO and Open Images counts before test sampling.
"""
from itertools import product
from pathlib import Path
import csv
import json
import math

import numpy as np


SIZES = (2000, 4000, 8000, 12000, 16000)
# Student-t quantiles at 0.975 with degrees of freedom equal to blocks minus one.
T975 = {40: 2.022690920036761, 80: 1.9904502102301285, 160: 1.9749962127674756,
        240: 1.9699394059169584, 320: 1.9674283869023717}
SEED = 20261213
REPLICATES = 10000
# H9, H10, H11a, H11b denote H_P, H_Q, H_D, H_R. H11c adds held-out Brier loss.
STEPS = ('H9', 'H10', 'H11a', 'H11b', 'H11c')
SCENARIOS = ('unchanged', 'conservative')


def _hash(x):
    """Unsigned counter mixing with modular 32-bit multiplication."""
    x = np.asarray(x, dtype=np.uint32)
    x = (x ^ (x >> 16)) * np.uint32(0x7FEB352D)
    x = (x ^ (x >> 15)) * np.uint32(0x846CA68B)
    return x ^ (x >> 16)


def _histogram(pair, source, n):
    """Counts of each of the 40 blocks in every simulated cohort."""
    base = _hash(_hash(_hash([SEED]) ^ source) ^ pair)
    draws = _hash(np.arange(n, dtype=np.uint32) ^ 0x9E3779B9)
    result = np.empty((REPLICATES, 40), dtype=np.float64)
    for start in range(0, REPLICATES, 1000):
        stop = min(REPLICATES, start + 1000)
        row = _hash(base ^ np.arange(start, stop, dtype=np.uint32))
        counter = _hash(row[:, None] ^ draws[None, :])
        idx = (counter.astype(np.float64) * (40.0 / 4294967296)).astype(np.int64)
        idx += 40 * np.arange(stop - start)[:, None]
        result[start:stop] = np.bincount(idx.ravel(), minlength=(stop-start)*40).reshape(-1, 40)
    return result


def _pass(w, x, n):
    """Test the original effect thresholds with paired sample means and standard errors."""
    # Columns are panel (O,L,OP,LP), metric (Brier,caught), comparator (S,strong).
    center = x.mean(axis=0)
    d = x - center
    mean = (w @ d) / n
    var = (w @ (d*d) - n*mean*mean) / (n-1)
    lower = center + mean - T975[n] * np.sqrt(np.maximum(0, var) / n)
    margins = np.tile([0.005, 0.005, 5., 5.], 4)
    return ((var > 0) & (lower > margins)).reshape(-1, 4, 2, 2)


def _joint(c, e):
    tests = np.stack([c[:, :2, 0].all((1, 2)), c[:, :2, 1].all((1, 2)),
                      e[:, :2].all((1, 2, 3)),
                      (c[:, 2:, 1] & e[:, 2:, 1]).all((1, 2)),
                      (c[:, 2:, 0] & e[:, 2:, 0]).all((1, 2))], axis=1)
    return np.logical_and.accumulate(tests, axis=1).sum(axis=0)


def _wilson(k):
    z = 1.959963984540054
    p = k / REPLICATES
    half = z * math.sqrt(p*(1-p)/REPLICATES + z*z/(4*REPLICATES**2))
    return (p + z*z/(2*REPLICATES) - half) / (1 + z*z/REPLICATES)


def simulate(root):
    """Return all 50 rows and choose the longest powered sequence before checking any targets."""
    with np.load(Path(root) / 'data' / 'pilot.npz', allow_pickle=False) as z:
        x, inventory = z['matrix'], z['inventory']
    if (x.shape != (40, 16) or not np.isfinite(x).all() or inventory.shape != (2,)
            or inventory.dtype.kind not in 'iu' or (inventory < 0).any()):
        raise ValueError('Invalid pilot dimensions, values or availability')
    mu = x.mean(axis=0)
    external = mu - 0.25 * np.maximum(0, mu) + 1.25 * (x - mu)
    rows = []
    for pair, (nc, ne) in enumerate(product(SIZES, repeat=2)):
        bc, be = nc // 50, ne // 50
        c = _pass(_histogram(pair, 0, bc), x, bc)
        external_draws = _histogram(pair, 1, be)
        for name, source in zip(SCENARIOS, (x, external)):
            successes = _joint(c, _pass(external_draws, source, be))
            row = dict(pair_id=pair, n_coco=nc, n_oi=ne, scenario=name,
                       feasible=bool(nc <= inventory[0] and ne <= inventory[1]),
                       seed=SEED, simulations=REPLICATES)
            for stage, count in zip(STEPS, successes):
                k = int(count)
                row[stage+'_successes'] = k
                row[stage+'_power'] = k / REPLICATES
                row[stage+'_wilson_lower'] = _wilson(k)
            rows.append(row)
    for stage in reversed(STEPS):
        pool = [v for v in rows if v['feasible'] and v['scenario'] == 'conservative'
                and v[stage+'_wilson_lower'] >= 0.8]
        if pool:
            selected = min(pool, key=lambda r: (r['n_coco'] + r['n_oi'], r['n_coco']))
            return rows, stage, selected
    raise ValueError('No powered sample-size pair')


def run(root, out=None):
    """Recompute all success counts, rates and Wilson bounds, then verify the selected design."""
    rows, stage, chosen = simulate(root)
    with (Path(root)/'evidence'/'power.csv').open(encoding='utf-8-sig', newline='') as f:
        target = list(csv.DictReader(f))
    if len(target) != len(rows):
        raise ValueError('Incomplete grid')
    error = 0.
    for row, expected in zip(rows, target):
        if set(expected) != set(row):
            raise ValueError('Unexpected power grid schema')
        for key, value in row.items():
            if isinstance(value, float):
                diff = abs(value-float(expected[key]))
                valid = diff <= 1e-12
                error = max(error, diff)
            else:
                valid = str(value) == expected[key]
            if not valid:
                raise ValueError(f"Power mismatch for {row['pair_id']} {row['scenario']} {key}")
    if (stage, chosen['n_coco'], chosen['n_oi']) != ('H11b', 2000, 2000):
        raise ValueError('Sample size or confirmation scope differs from the paper')
    if out is not None:
        with (out/'power.csv').open('w', newline='', encoding='utf8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    return dict(status='PASS', pairs=len(rows)//2, scenarios=2, rows=len(rows),
                simulations=len(rows)*REPLICATES, success_counts=len(rows)*len(STEPS),
                max_abs_rate_or_bound_error=error, active_through=stage, selected=chosen)


if __name__ == '__main__':
    print(json.dumps(run(Path(__file__).resolve().parent), indent=2, allow_nan=False))
