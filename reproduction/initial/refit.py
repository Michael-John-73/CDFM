"""Re-fit the logistic models, calibration and development ablation from derived inputs.

Only NumPy and the Python standard library are needed. Each development array is
ordered by source block, established path, and the two messages of each of 50
groups. Identical starts are stored once per message per block. The fixed GRU
outputs in the development archive are inputs to the logistic fits. Test rows
are never loaded here.
"""
from pathlib import Path
import csv
import json

import numpy as np

PATHS = ('BA', 'CB', 'AC', 'ACB', 'BAC', 'CBA', 'ABCA', 'BCAB', 'ABCAB', 'BCABC')
MAIN = ('S', 'U', 'PRE_MIN', 'PRE_7', 'PRE_29')
ABLATION = ('S', 'S_min', 'S_median', 'S_six', 'U', 'S_full')
PENALTY = 0.01  # Gradient multiplier from the 0.005 squared-norm penalty.


def _require(test, message):
    if not test:
        raise ValueError(message)


def _data(root):
    with np.load(root / 'data' / 'development.npz', allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    expected = {'fit_seed11': (120, 10, 100), 'fit_priority': (120, 10, 100),
                'cal_recurrent': (20, 10, 100, 5), 'cal_changed': (20, 10, 100)}
    for k, n in [('fit', 120), ('cal', 20)]:
        expected[k+'_start'] = (n, 100, 29)
        expected[k+'_previous'] = (n, 10, 100, 29)
        expected[k+'_outcome'] = (n, 10, 100)
    _require(set(a) == set(expected), 'Development schema')
    for k, shape in expected.items():
        v = a[k]
        _require(v.shape == shape and np.isfinite(v).all(), 'Invalid array '+k)
        if k.endswith('outcome'):
            _require(np.isin(v, [0, 1]).all() and 0 < v.mean() < 1, 'Outcome grid')
    for k in ('fit_seed11', 'cal_recurrent'):
        _require(a[k].min() >= 0 and a[k].max() <= 1, 'Invalid GRU input')
    _require(a['cal_changed'].dtype.kind == 'u' and a['cal_changed'].max() <= 256, 'Changed bits')
    _require((np.sort(a['fit_priority'], axis=-1) == np.arange(100)).all(), 'Tie priorities')
    return a


def _columns(a, split):
    """Return 19 path, 29 start, one recurrent and 29 pre-final features."""
    start = a[split+'_start']
    n = len(start)
    path = np.array([[len(p), *(int(c == p[-1]) for c in 'ABC'),
                      *(int(op == c) for op in p.ljust(5) for c in 'ABC')] for p in PATHS])
    x = np.empty((n, 10, 100, 78), dtype=np.float64)
    x[..., :19] = path[:, None, :]
    x[..., 19:48] = start[:, None, :, :]
    x[..., 48] = a['fit_seed11'] if split == 'fit' else a['cal_recurrent'][..., 0]
    x[..., 49:] = a[split+'_previous']
    return x.reshape(-1, 78), a[split+'_outcome'].reshape(-1).astype(np.float64)


def _design(all_x, name):
    margins = all_x[:, 56:63]
    if name == 'S':
        return all_x[:, :49]
    if name in ('PRE_29', 'S_full'):
        return all_x
    extra = {'S_min': margins[:, :1], 'S_median': margins[:, 3:4],
             'S_six': margins[:, 1:], 'U': margins,
             'PRE_MIN': margins[:, :1], 'PRE_7': margins}[name]
    base = all_x[:, :19] if name in ('PRE_MIN', 'PRE_7') else all_x[:, :49]
    return np.concatenate((base, extra), axis=1)


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def _fit(x, y):
    """Newton steps for a mean binary cross-entropy with an unpenalized intercept."""
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd <= 1e-8, 1.0, sd)
    d = np.empty((len(y), x.shape[1]+1), dtype=np.float64)
    d[:, 0] = 1
    d[:, 1:] = (x - mu) / sd
    beta = np.zeros(d.shape[1])
    ridge = np.eye(len(beta)) * PENALTY
    ridge[0, 0] = 0
    for _ in range(60):
        q = _sigmoid(d @ beta)
        g = d.T @ (q - y) / len(y)
        h = d.T @ (d * (q * (1 - q))[:, None]) / len(y)
        update = np.linalg.solve(h + ridge, g + ridge @ beta)
        beta -= update
        if np.max(np.abs(update)) < 1e-9 and np.isfinite(beta).all():
            return {'mu': mu, 'sd': sd, 'beta': beta}
    raise ArithmeticError('Ridge fit did not converge')


def _score(x, model):
    return _sigmoid(((x - model['mu']) / model['sd']) @ model['beta'][1:] + model['beta'][0])


def _calibrate(p, y):
    """Solve the unpenalized two-parameter logistic fit on the separate calibration groups.

    All reported fits in this module have an interior solution. Constrain the
    line search to the allowed positive-slope domain and check convergence.
    """
    x = _logit(p)
    mean, scale = x.mean(), x.std()
    _require(scale > 0, 'Constant calibration predictor')
    z = (x - mean) / scale
    a, b = _logit(y.mean()), 1e-6 * scale
    for _ in range(100):
        t = a + b * z
        q = _sigmoid(t)
        w = q * (1 - q)
        g = np.array([(q-y).mean(), ((q-y)*z).mean()])
        cross = (w*z).mean()
        h = np.array([[w.mean(), cross], [cross, (w*z*z).mean()]])
        update = np.linalg.solve(h, g)
        value = np.mean(np.logaddexp(0, t) - y*t)
        step = 1.0
        for _ in range(50):
            new_a, new_b = a - step * update[0], b - step * update[1]
            t_new = new_a + new_b * z
            if new_b >= 1e-6*scale:
                proposed = np.mean(np.logaddexp(0, t_new) - y*t_new)
                if proposed <= value - 1e-4*step*(g @ update) + 1e-15:
                    break
            step *= 0.5
        else:
            raise ArithmeticError('Calibration line search failed')
        a, b = new_a, new_b
        if np.max(np.abs(update)) < 1e-9:
            return np.array([a - b*mean/scale, b/scale])
    raise ArithmeticError('Calibration fit did not converge')


def _csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def _target_cal(root):
    return {r['method']: np.array([float(r['a']), float(r['b'])])
            for r in _csv(root / 'evidence' / 'calibration.csv')}


def _error(actual, target, tolerance, name):
    _require(actual.shape == target.shape, 'Shape mismatch '+name)
    delta = float(np.max(np.abs(actual - target)))
    _require(delta <= tolerance, f'{name} difference {delta:.5g} exceeds {tolerance:.5g}')
    return delta


def _refit(a):
    x, y = _columns(a, 'fit')
    cx, cy = _columns(a, 'cal')
    fitted, calibrated = {}, {}
    for name in MAIN:
        fitted[name] = _fit(_design(x, name), y)
        calibrated[name] = _calibrate(_score(_design(cx, name), fitted[name]), cy)
    calibrated['B3_MEAN'] = _calibrate(a['cal_recurrent'].mean(axis=-1, dtype=np.float64).ravel(), cy)
    calibrated['BIT_DIFF'] = _calibrate(a['cal_changed'].ravel() / 256, cy)
    return fitted, calibrated


def fit_parameters(root):
    """Return newly fitted parameters without loading frozen weights or published outcomes."""
    return _refit(_data(Path(root)))


def _ablate(a, root):
    x, y = _columns(a, 'fit')
    cx, cy = _columns(a, 'cal')
    records = _csv(root / 'evidence' / 'ablation_blocks.csv')
    target = {(int(r['block']), r['model'], r['panel']): r for r in records}
    _require(len(target) == len(records) == 1440, 'Ablation grid')
    largest = 0.
    totals = {m: {p: dict(n=0, caught=0, sse=0.) for p in ('O', 'L')} for m in ABLATION}
    for fold in range(5):
        held = np.arange(120) % 5 == fold
        keep = ~np.repeat(held, 1000)
        vx, vy = x[~keep], y[~keep].reshape(-1, 10, 100)
        tx, ty = x[keep], y[keep]
        priority = a['fit_priority'][held]
        for method in ABLATION:
            fit = _fit(_design(tx, method), ty)
            intercept, slope = _calibrate(_score(_design(cx, method), fit), cy)
            p = _score(_design(vx, method), fit)
            q = _sigmoid(intercept + slope*_logit(p)).reshape(vy.shape)
            chosen = np.lexsort((priority, -q), axis=-1)[..., :10]
            hits = np.take_along_axis(vy, chosen, axis=-1)
            for panel, sl in [('O', slice(0, 6)), ('L', slice(6, 10))]:
                t = totals[method][panel]
                counts = hits[:, sl].sum(axis=(1, 2))
                loss = ((vy[:, sl] - q[:, sl])**2).sum(axis=(1, 2))
                n = vy[0, sl].size
                for i, block in enumerate(np.flatnonzero(held)):
                    r = target[block, method, panel]
                    _require(int(r['fold']) == fold and int(r['requests']) == n and
                             int(r['failed']) == vy[i, sl].sum() and int(r['caught']) == counts[i],
                             f'Ablation count mismatch {block} {method} {panel}')
                    error = abs(float(loss[i]) - float(r['squared_error']))
                    _require(error <= 1e-7, f'Ablation loss mismatch {block} {method} {panel}')
                    largest = max(largest, error)
                t['n'] += n * len(loss)
                t['caught'] += int(counts.sum())
                t['sse'] += float(loss.sum())
    for panels in totals.values():
        for t in panels.values():
            t['brier'] = t.pop('sse') / t['n']
    return dict(fits=30, matched_blocks=len(target), max_abs_block_sse=largest, pooled=totals)


def _forward(infer, models, starts, prefix):
    p = infer(models, starts.reshape(-1, 29), PATHS, prefix)
    _require(p.shape == (len(starts)*100, 10), 'GRU development grid')
    return p.reshape(len(starts), 100, 10).transpose(0, 2, 1).astype(np.float64)


def check_direct(root, infer):
    """Check the calibration map for the independently evaluated refitted GRU."""
    root = Path(root)
    a = _data(root)
    with np.load(root / 'data' / 'models.npz', allow_pickle=False) as models:
        raw = _forward(infer, models, a['cal_start'], 'DIRECT_REFIT').ravel()
    coef = _calibrate(raw, a['cal_outcome'].ravel().astype(np.float64))
    err = _error(coef, _target_cal(root)['DIRECT_REFIT'], 1e-5, 'Refitted GRU calibration')
    return {'a': float(coef[0]), 'b': float(coef[1]), 'max_abs': err}


def check_recurrent(root, infer):
    """Recompute development GRU inputs and re-fit calibration maps using these outputs.

    The 120,000 fitting rows use the frozen seed-11 prediction. Calibration
    requires all five seed predictions and the separate refitted classifier.
    The tolerance accommodates the change from the original GPU arithmetic.
    """
    root = Path(root)
    a = _data(root)
    target = _target_cal(root)
    seeds = (11, 23, 37, 53, 71)
    errors = {}
    with np.load(root / 'data' / 'models.npz', allow_pickle=False) as models:
        a11 = _forward(infer, models, a['fit_start'], 'GRU11')
        errors['fit_seed11'] = _error(a11, a['fit_seed11'], 1e-5, 'GRU11 fitting feature')
        outputs = []
        for j, seed in enumerate(seeds):
            p = _forward(infer, models, a['cal_start'], 'GRU'+str(seed))
            errors['cal_seed'+str(seed)] = _error(
                p, a['cal_recurrent'][..., j], 1e-5, 'GRU calibration feature')
            outputs.append(p)
        direct = _forward(infer, models, a['cal_start'], 'DIRECT_REFIT')
    a['fit_seed11'] = a11
    a['cal_recurrent'] = np.stack(outputs, axis=-1)
    fitted, calibrated = _refit(a)
    calibrated['DIRECT_REFIT'] = _calibrate(direct.ravel(), a['cal_outcome'].ravel().astype(np.float64))
    delta = {m: _error(v, target[m], 1e-5, m+' calibration') for m, v in calibrated.items()}
    with np.load(root / 'data' / 'models.npz', allow_pickle=False) as params:
        fitted_diff = {m: _error(fitted[m]['beta'], params[m+'_beta'], 1e-5, m+' beta')
                       for m in MAIN}
    return dict(status='PASS', inputs_max_abs=errors, calibration_max_abs=delta,
                beta_max_abs=fitted_diff, calibrated={k: v.tolist() for k, v in calibrated.items()})


def run(root):
    """Fit on 120,000 rows, calibrate on 20,000 and reproduce all ablation block results."""
    root = Path(root)
    a = _data(root)
    fitted, calibrated = _refit(a)
    target = _target_cal(root)
    with np.load(root / 'data' / 'models.npz', allow_pickle=False) as params:
        errors = {}
        for name in MAIN:
            errors[name] = {k: _error(v, params[name+'_'+k], 1e-8, name+' '+k)
                            for k, v in fitted[name].items()}
    cal_error = {m: _error(coef, target[m], 1e-8, m+' calibration') for m, coef in calibrated.items()}
    return dict(status='PASS', fits=len(fitted), fit_rows=120000, calibration_rows=20000,
                parameter_max_abs=errors, calibration_max_abs=cal_error, ablation=_ablate(a, root))


if __name__ == '__main__':
    print(json.dumps(run(Path(__file__).resolve().parent), indent=2, allow_nan=False))
