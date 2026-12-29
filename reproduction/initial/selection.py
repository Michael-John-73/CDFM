"""Recompute comparator choice from 20,000 selection requests, before pilot planning.

The main comparison uses equal weights for the six-path and four-path panels.
Methods within each family are listed in the original tie-priority order.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import gru
import refit


STRONG = ('B0', 'PATH', 'START7', 'B1', 'B2', 'B3_11', 'B3_MEAN', 'DIRECT_REFIT')
LIGHT = ('PRE_MIN', 'PRE_7', 'BIT_DIFF')
PATHS = refit.PATHS
GRID = (20, 10, 100)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _rates(events):
    """B0 uses training prevalence. PATH uses each observed path's prevalence.
    B2 combines survival rates conditional on each path's terminal operator.
    """
    mean_path = events.mean(axis=(0, 2))
    terminal = {op: mean_path[[p[-1] == op for p in PATHS]].mean() for op in 'ABC'}
    failure = [1 - np.prod([1 - terminal[op] for op in p]) for p in PATHS]
    broadcast = lambda x: np.broadcast_to(np.asarray(x).reshape(1, 10, 1), GRID)
    return {'B0': np.full(GRID, events.mean()), 'PATH': broadcast(mean_path),
            'B2': broadcast(failure)}


def _path_design(name, starts, margins=None):
    n = len(starts)
    shape = (n, len(PATHS), 100)
    start = np.broadcast_to(starts[:, None, :, :], shape+(29,))
    if name == 'B1':
        summaries = []
        for p in PATHS:
            q = np.array([dict(A=95, B=70, C=50)[c] for c in p])
            summaries.append([len(p), *(p.count(c) for c in 'ABC'), q.mean(), q.min(), q.max(), q.std()])
        info = np.broadcast_to(np.array(summaries)[:, None, :], shape+(8,))
        features = np.concatenate((start, info), axis=-1)
    else:
        slots = np.array([[len(p), *(p[-1] == c for c in 'ABC'),
                          *(op == c for op in p.ljust(5) for c in 'ABC')] for p in PATHS])
        path = np.broadcast_to(slots[:, None, :], shape+(19,))
        if name == 'START7':
            value = start[..., 7:14]
        elif name in ('PRE_MIN', 'PRE_7'):
            value = margins[..., :1] if name == 'PRE_MIN' else margins
        else:
            raise ValueError(name)
        features = np.concatenate((path, value), axis=-1)
    return features.reshape(-1, features.shape[-1]).astype(np.float64, copy=False)


def _scores(root, data, infer):
    with np.load(root/'data'/'development.npz', allow_pickle=False) as dev:
        train, y = dev['fit_start'], dev['fit_outcome']
    raw = _rates(y)
    cal = refit._target_cal(root)
    for m in STRONG[:6]:
        cal[m] = data[m+'_cal']
    fit_error = {}
    with np.load(root/'data'/'models.npz', allow_pickle=False) as models:
        for m in ('START7', 'B1', 'PRE_MIN', 'PRE_7'):
            bank = data if m in ('START7', 'B1') else models
            coeff = {k: bank[m+'_'+k] for k in ('mu', 'sd', 'beta')}
            if m in ('START7', 'B1'):
                actual = refit._fit(_path_design(m, train), y.ravel().astype(np.float64))
                fit_error[m] = max(refit._error(actual[k], coeff[k], 1e-8, m+' '+k) for k in coeff)
                coeff = actual
            x = _path_design(m, data['start'], data['margins'])
            raw[m] = refit._score(x, coeff).reshape(GRID)
        seeds = [refit._forward(infer, models, data['start'], 'GRU'+str(k))
                 for k in (11, 23, 37, 53, 71)]
        raw['B3_11'] = seeds[0]
        raw['B3_MEAN'] = np.mean(seeds, axis=0)
        raw['DIRECT_REFIT'] = refit._forward(infer, models, data['start'], 'DIRECT_REFIT')
    raw['BIT_DIFF'] = data['changed'] / 256
    scores = {}
    for name in STRONG+LIGHT:
        a, b = cal[name]
        _check(raw[name].shape == GRID and np.logical_and(raw[name] >= 0, raw[name] <= 1).all()
               and np.isfinite([a,b]).all() and b >= 1e-6, name+' selection probabilities')
        scores[name] = refit._sigmoid(a + b * refit._logit(raw[name]))
    return scores, fit_error


def compute(root, infer=gru.infer):
    """Select endpoint-specific winners before reading the saved selection table."""
    root = Path(root)
    with np.load(root/'data'/'selection.npz', allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    tie = data['priority']
    _check(tie.shape == GRID and (np.sort(tie, axis=-1) == np.arange(100)).all(), 'Selection tie order')
    _check(data['start'].shape == (20, 100, 29) and data['margins'].shape == GRID+(7,)
           and data['changed'].shape == GRID and data['changed'].dtype.kind == 'u'
           and data['changed'].max() <= 256, 'Selection inputs')
    scores, errors = _scores(root, data, infer)
    order = {k: np.lexsort((tie, -v), axis=-1)[..., :10] for k, v in scores.items()}
    y = data['outcome']
    _check(y.shape == GRID and np.isin(y, (0, 1)).all(), 'Selection labels')
    table = {}
    for name, q in scores.items():
        hits = np.take_along_axis(y, order[name], axis=-1)
        row = {}
        for panel, sl in [('O', slice(0,6)), ('L', slice(6,10))]:
            row['brier_'+panel] = float(np.mean((q[:, sl]-y[:, sl])**2))
            row['caught_'+panel] = int(hits[:, sl].sum()) * 1000 / y[:, sl].size
        for metric in ('brier', 'caught'):
            row[metric] = (row[metric+'_O']+row[metric+'_L'])/2
        table[name] = row
    selected = {}
    for tag, methods in [('', STRONG), ('light_', LIGHT)]:
        selected[tag+'brier'] = min(methods, key=lambda m: table[m]['brier'])
        selected[tag+'caught'] = max(methods, key=lambda m: table[m]['caught'])
    return table, selected, errors


def run(root, infer=gru.infer):
    table, selected, errors = compute(root, infer)
    with (Path(root)/'evidence'/'selection.csv').open(encoding='utf-8-sig', newline='') as f:
        targets = list(csv.DictReader(f))
    _check(tuple(v['method_id'] for v in targets) == STRONG+LIGHT, 'Candidate set and order')
    delta = {}
    for target in targets:
        m = target['method_id']
        _check(target['fold'] == 'main' and target['family'] == ('strong' if m in STRONG else 'light'),
               m+' selection family')
        for k, v in table[m].items():
            error = abs(v - float(target[k]))
            tol = 1e-6 if k.startswith('brier') and m in STRONG[-3:] else 1e-10
            _check(error <= tol, f'{m} {k} differs by {error}')
            delta[k] = max(delta.get(k, 0.), error)
    _check(selected == dict(brier='DIRECT_REFIT', caught='B3_MEAN', light_brier='PRE_7',
                            light_caught='BIT_DIFF'), 'Selected comparators differ')
    return dict(status='PASS', requests=20000, candidates=len(table), selected=selected,
                max_abs=delta, parameter_max_abs=errors, table=table)


if __name__ == '__main__':
    print(json.dumps(run(Path(__file__).resolve().parent), indent=2, allow_nan=False))
