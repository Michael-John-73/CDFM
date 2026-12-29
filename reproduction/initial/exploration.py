"""Earlier feature exploration using eight group folds and 100 requests per path per fold.

Array axes are the ordinal group in the original hash order, path and payload
position. Each source contributes both messages to all ten established paths.
The ordinal priority encodes the original hash tie rule without disclosing IDs.
The fixed seed-11 prediction is a feature. No additional calibration is applied.
"""
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import refit


def compute(root):
    """Calculate out-of-fold forecasts and within-fold, within-path top-ten yields."""
    with np.load(Path(root) / 'data' / 'exploration.npz', allow_pickle=False) as z:
        start, pre, seed = z['start'], z['previous'], z['seed11']
        priority, y = z['priority'], z['outcome']
    dims = (400, 10, 2)
    if (start.shape != (400, 2, 29) or pre.shape != dims+(29,) or seed.shape != dims
            or priority.shape != dims or y.shape != dims or not np.isin(y, (0, 1)).all()
            or not np.array_equal(np.sort(priority.ravel()), np.arange(8000))
            or not np.isfinite(start).all() or not np.isfinite(pre).all()
            or not np.logical_and(seed >= 0, seed <= 1).all()):
        raise ValueError('Invalid exploration data')
    paths = [[len(p), *(p[-1] == c for c in 'ABC'),
              *(ch == c for ch in p.ljust(5) for c in 'ABC')] for p in refit.PATHS]
    features = np.empty(dims+(78,), dtype=np.float64)
    features[..., :19] = np.asarray(paths)[:, None, :]
    features[..., 19:48] = start[:, None, :, :]
    features[..., 48] = seed
    features[..., 49:] = pre
    order = priority.ravel().argsort()
    x = features.reshape(-1, 78)[order]
    labels = y.ravel()[order].astype(np.float64)
    fold = np.repeat(np.arange(400) % 8, 20)[order]
    path = np.broadcast_to(np.arange(10)[:, None], dims).ravel()[order]
    panels = {'O': path < 6, 'L': path >= 6}
    results = {}
    for name in ('seed11', 'path', 'S', 'U', 'PRE_29', 'PRE_MIN', 'PRE_7'):
        q = seed.ravel()[order].copy()
        if name != 'seed11':
            design = x[:, :19] if name == 'path' else refit._design(x, name)
            for k in range(8):
                held = fold == k
                if held.sum() != 1000:
                    raise ValueError('Incomplete exploration fold')
                model = refit._fit(design[~held], labels[~held])
                q[held] = refit._score(design[held], model)
        selected = np.zeros(len(q), dtype=bool)
        for k in range(8):
            for p in range(10):
                idx = np.flatnonzero((fold == k) & (path == p))
                if idx.size != 100:
                    raise ValueError('Incomplete exploration queue')
                chosen = idx[np.argsort(-q[idx], kind='stable')[:10]]
                selected[chosen] = True
        results[name] = {}
        for panel, which in panels.items():
            audited = which & selected
            results[name][panel] = dict(requests=int(which.sum()), audited=int(audited.sum()),
                                        failures=int(labels[which].sum()), caught=int(labels[audited].sum()),
                                        brier=float(np.mean((q[which]-labels[which])**2)))
    return results


def run(root):
    results = compute(root)
    # Published precision of the development comparison. Each tuple contains
    # the short and long panel losses and their two corresponding counts.
    check = {'seed11': (0.196924, 0.226333, 254, 218),
             'path': (0.197717, 0.224472, 172, 130),
             'S': (0.187887, 0.214203, 241, 204),
             'U': (0.152202, 0.160676, 323, 269),
             'PRE_29': (0.151482, 0.158898, 324, 272),
             'PRE_MIN': (0.154229, 0.163743, 296, 246),
             'PRE_7': (0.153513, 0.160704, 303, 263)}
    for m, expected in check.items():
        for j, (panel, n, failures) in enumerate([('O', 4800, 1621), ('L', 3200, 1389)]):
            r = results[m][panel]
            if (r['requests'] != n or r['audited'] != n//10 or r['failures'] != failures
                    or round(r['brier'], 6) != expected[j] or r['caught'] != expected[j+2]):
                raise ValueError(f'Exploration mismatch for {m} on {panel}')
    return dict(status='PASS', groups=400, requests=8000, folds=8, training_groups=350,
                validation_groups=50, fits=48, objective_penalty=refit.PENALTY/2, results=results)


if __name__ == '__main__':
    print(json.dumps(run(Path(__file__).resolve().parent), indent=2, allow_nan=False))
