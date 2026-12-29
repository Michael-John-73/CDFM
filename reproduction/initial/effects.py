"""Reproduce paired tests, policy comparisons and queue sensitivity from anonymized rows.

The calculations use scores derived by the caller and anonymous tie priorities.
Reference summaries are read only after the new tables have been computed.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

SOURCES = ("COCO", "OI")
METHODS = ("S", "U", "PRE_MIN", "PRE_7", "PRE_29", "BIT_DIFF", "DIRECT_REFIT", "B3_MEAN", "SHUFFLE")
PANELS = {"O": (0, 6), "L": (6, 10), "OP": (10, 16), "LP": (16, 20)}
PATHS = tuple("BA CB AC ACB BAC CBA ABCA BCAB ABCAB BCABC AAB BAA BBC CBB CCA ACC ACBA BACB BACAB ACBBC".split())
GRID = (2, 40, 20, 100)
T975 = 2.022690920036761  # Student quantile with 39 degrees of freedom
REPARTITION = ("S", "U", "B3_MEAN", "PRE_7", "BIT_DIFF", "PRE_29")


def _check(value, context):
    if not value:
        raise ValueError(f"Reproduction mismatch in {context}")


def _mix(bits):
    """Counter stream. Multiplication wraps at 32 bits."""
    x = np.array(bits, dtype=np.uint32, ndmin=1)
    x ^= x >> 16
    x *= np.uint32(0x7FEB352D)
    x ^= x >> 15
    x *= np.uint32(0x846CA68B)
    return x ^ (x >> 16)


def _bootstrap(matrix, source):
    """Resample all 16 columns jointly within each source."""
    _check(matrix.shape == (40, 16), "paired bootstrap shape")
    seed = _mix(_mix(_mix(20261213) ^ np.uint32(source)) ^ np.uint32(25))
    rows = _mix(np.arange(10000, dtype=np.uint32) ^ seed)
    draws = _mix(np.arange(40, dtype=np.uint32) ^ np.uint32(0x9E3779B9))
    ix = (_mix(rows[:, None] ^ draws) * np.uint64(40)) >> np.uint64(32)
    means = np.empty((10000, matrix.shape[1]))
    for j in range(0, 10000, 500):
        means[j:j+500] = matrix[ix[j:j+500]].mean(axis=1)
    return np.percentile(means, [2.5, 97.5], axis=0).T


def _interval(x):
    _check(x.shape == (40,) and np.isfinite(x).all(), "block effects")
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    radius = T975 * sd / math.sqrt(len(x))
    return mean, sd, mean - radius, mean + radius


def _contrasts(scores, ranks, y):
    contrasts, blocks = [], []
    for d, source in enumerate(SOURCES):
        effects = []
        for panel, (start, end) in PANELS.items():
            ix = np.s_[d, :, start:end, :]
            labels = y[ix]
            n = (end-start)*100
            for metric, margin, strong in (("brier", 0.005, "DIRECT_REFIT"), ("caught", 5.0, "B3_MEAN")):
                if start >= 10:
                    hypothesis = "H11c" if metric=="brier" else "H11b"
                elif source=="OI":
                    hypothesis = "H11a"
                else:
                    hypothesis = "H9" if metric=="brier" else "H10"
                for slot, method in (("S", "S"), ("strong", strong)):
                    if metric=="brier":
                        gains = (scores[method][ix]-labels)**2 - (scores["U"][ix]-labels)**2
                    else:
                        selected = (ranks["U"][ix] <= 10).astype(np.int64) - (ranks[method][ix] <= 10)
                        gains = 1000 * selected * labels
                    sums = gains.sum(axis=(1, 2))
                    x = sums / n
                    effects.append(x)
                    spec = dict(dataset=source, panel=panel, metric=metric, comparator_slot=slot, method_id=method)
                    for i, total in enumerate(sums):
                        blocks.append(dict(**spec, block_id=f"{source}_test_{i:05d}", numerator=float(total),
                                           denominator=n, effect=x[i], missing_count=0))
                    center, sd, low, high = _interval(x)
                    status = ("NOT_EVALUABLE" if sd==0 else "SUPPORTED" if low>margin else
                              "MARGIN_NOT_MET" if high<=margin else "INCONCLUSIVE")
                    contrasts.append(dict(**spec, hypothesis=hypothesis, blocks=40, mean=center, sd=sd,
                                          lower=low, upper=high, margin=margin, raw_verdict=status))
        for row, (lo, hi) in zip(contrasts[-16:], _bootstrap(np.column_stack(effects), d), strict=True):
            row.update(bootstrap_lower=lo, bootstrap_upper=hi)

    decisions = {}
    failed = None
    for hypothesis, n in zip(("H9", "H10", "H11a", "H11b", "H11c"), (4,4,8,8,8), strict=True):
        subset = [c for c in contrasts if c["hypothesis"]==hypothesis]
        _check(len(subset)==n, hypothesis)
        reason = "OUTSIDE_J08" if hypothesis=="H11c" else f"AFTER_{failed}" if failed else ""
        for r in subset:
            r.update(verdict="DESCRIPTIVE_ONLY" if reason else r["raw_verdict"], reason=reason)
        decision = "DESCRIPTIVE_ONLY" if reason else "SUPPORTED"
        if not reason:
            for status in ("INCONCLUSIVE", "NOT_EVALUABLE", "MARGIN_NOT_MET"):
                if any(c["raw_verdict"]==status for c in subset):
                    decision, failed = status, hypothesis
        decisions[hypothesis] = decision
    return dict(contrasts=contrasts, block_effects=blocks), decisions


def _diagnostic(probability, events):
    """Fit logistic calibration intercept and slope solely as diagnostics."""
    p = np.clip(probability, 1e-12, 1-1e-12)
    z = np.log(p/(1-p))
    center, scale = z.mean(), z.std()
    _check(scale>1e-10 and 0 < events.sum() < events.size, "diagnostic outcome variation")
    x = (z-center)/scale
    a = b = 0.
    for _ in range(60):
        q = 1/(1+np.exp(-a-b*x))
        w = q*(1-q)
        g0, g1 = (q-events).mean(), ((q-events)*x).mean()
        h0, h1, h2 = w.mean(), (w*x).mean(), (w*x*x).mean()
        det = h0*h2-h1*h1
        _check(det > 1e-15, "diagnostic Hessian")
        da, db = (h2*g0-h1*g1)/det, (h0*g1-h1*g0)/det
        change = max(abs(da), abs(db))
        a -= da/max(1., change)
        b -= db/max(1., change)
        if change < 1e-9:
            return a-b*center/scale, b/scale
    raise ArithmeticError("Diagnostic regression did not converge")


def _calibration(scores, ranks, raw, y):
    panels, paths, bins = [], [], []
    for d, source in enumerate(SOURCES):
        for method in METHODS:
            for panel, (i,j) in PANELS.items():
                spec = dict(dataset=source, panel=panel, method=method)
                for path in [*range(i,j), None]:
                    ix = np.s_[d, :, i:j, :] if path is None else np.s_[d, :, path, :]
                    obs, q = y[ix], scores[method][ix]
                    chosen = ranks[method][ix]<=10
                    row = dict(**spec, n=obs.size, failures=int(obs.sum()), event_rate=obs.mean(),
                               mean_prediction=q.mean(), brier=((q-obs)**2).mean(),
                               selected=int(chosen.sum()), caught=int(obs[chosen].sum()))
                    if raw is not None:
                        raw_loss = (raw[method][ix]-obs)**2
                        row["raw_brier"] = raw_loss.mean()
                    if path is not None:
                        paths.append(dict(path=PATHS[path], **row))
                        continue
                    a,b = _diagnostic(q, obs)
                    panels.append(dict(**row, diagnostic_intercept=a, diagnostic_slope=b))
                    assignment = np.minimum((10*q).astype(int),9)
                    for k in range(10):
                        mask = assignment==k
                        n = int(mask.sum())
                        events = int(obs[mask].sum())
                        item = dict(**spec, bin=k, n=n, events=events,
                                    mean_prediction=q[mask].mean() if n else "",
                                    event_rate=events/n if n else "",
                                    sum_sq_error=((q[mask]-obs[mask])**2).sum())
                        if raw is not None:
                            item["sum_raw_sq_error"] = raw_loss[mask].sum()
                        bins.append(item)
    details = []
    for level, rows, field in (("paths",paths,"path"),("panels",panels,"panel")):
        for r in rows:
            if r["method"] in (*REPARTITION, "DIRECT_REFIT"):
                details.append(dict(dataset=r["dataset"], method=r["method"], level=level, key=r[field],
                                    n=r["n"], brier=r["brier"], caught=r["caught"]))
    return dict(panel_scores=panels, path_scores=paths, reliability=bins, policy_details=details)


def _policies(scores, ranks, y, prev, errors, previous_errors, tie, start_errors, raw):
    result = {key:[] for key in ("policy_sensitivity", "overlap", "transitions", "bit_errors", "quota")}
    matched_pairs = 0
    for i, path in enumerate(PATHS):
        if path[:-1] in PATHS:
            _check(np.array_equal(errors[:,:,PATHS.index(path[:-1])],previous_errors[:,:,i]), "prefix "+path)
            matched_pairs += errors[0,:,i].size
    _check(start_errors.shape==GRID and np.all(start_errors == start_errors[:,:,:1,:]), "common start")
    for d, source in enumerate(SOURCES):
        final, prior = y[d], prev[d]
        counts = errors[d]
        start = start_errors[d,:,0,:]
        result["bit_errors"].append(dict(dataset=source, n=counts.size, final_bits=256*counts.size,
            unique_starts=start.size, start_failures=int((start>0).sum()), checked_end_prefix_pairs=matched_pairs,
            incorrect_bits=int(counts.sum()), ber=counts.mean()/256, one_bit_failures=int((counts==1).sum()),
            failures=int(final.sum()), success_success=int((~prior & ~final).sum()),
            success_failure=int((~prior & final).sum()), failure_success=int((prior & ~final).sum()),
            failure_failure=int((prior & final).sum())))
        if raw is not None:
            result["bit_errors"][-1]["bit_change_matches_pre_final_ber"] = int(
                (raw["BIT_DIFF"][d]==previous_errors[d]/256).sum())
        for label, mask in (("failure_failure", prior & final), ("success_failure", ~prior & final)):
            result["transitions"].append(dict(dataset=source, stratum=label, n=int(mask.sum()),
                S=int(mask[ranks["S"][d]<=10].sum()), U=int(mask[ranks["U"][d]<=10].sum())))

        mixed = {}
        for m in METHODS:
            flat = scores[m][d].reshape(40,2000)
            order = np.lexsort((tie[d].reshape(40,2000), -flat), axis=-1)
            mixed[m] = (order.argsort(axis=-1)<200).reshape(final.shape)
        for k in (5, 10, 20, None):
            selected = {m:ranks[m][d]<=k for m in METHODS} if k else mixed
            policy = f"top{k}" if k else "mixed10"
            u = selected["U"]
            for m, mask in selected.items():
                if k==10 and m in (*REPARTITION,"SHUFFLE"):
                    result["quota"].append(dict(dataset=source, method=m, requests=final.size,
                        failures=int(final.sum()), selected=int(mask.sum()), caught=int(final[mask].sum()),
                        missed=int(final[~mask].sum())))
                result["policy_sensitivity"].append(dict(
                    dataset=source, method=m, policy=policy, n=final.size, selected=int(mask.sum()),
                    caught=int(final[mask].sum()), missed=int(final[~mask].sum()),
                    successful_selected=int((mask & ~final).sum()),
                    persistent=int((mask & final & prior).sum()), new=int((mask & final & ~prior).sum())))
                if m!="U":
                    result["overlap"].append(dict(dataset=source, comparator=m, policy=policy,
                        selected_both=int((u & mask).sum()), caught_both=int((u & mask & final).sum()),
                        caught_U_only=int((u & ~mask & final).sum()),
                        caught_comparator_only=int((~u & mask & final).sum()),
                        missed_both=int((~u & ~mask & final).sum())))
    return result


def _repartition(scores, ranks, y, prev, tie):
    """Hold paths and both messages together. Reorder image groups, never labels alone."""
    original, intervals, rows, summaries = [], [], [], []
    rng = np.random.Generator(np.random.PCG64(20261218))
    for d, source in enumerate(SOURCES):
        totals = {}
        for method in REPARTITION:
            detected = (ranks[method][d]<=10) & y[d]
            totals[method] = dict(caught=detected.sum((1,2)), persistent=(detected & prev[d]).sum((1,2)),
                                  new=(detected & ~prev[d]).sum((1,2)))
            for block in range(40):
                original.append(dict(dataset=source, block=block+1, method=method,
                    **{k:int(v[block]) for k,v in totals[method].items()}))
        for comparator in ("S", "BIT_DIFF"):
            for endpoint, values in totals["U"].items():
                delta = values-totals[comparator][endpoint]
                center, _, low, high = _interval(delta/2)
                intervals.append(dict(dataset=source, comparator=comparator, endpoint=endpoint, blocks=40,
                                      difference_count=int(delta.sum()), delta_per_1000=center, lower=low, upper=high))

        def by_path(a):
            return a[d].transpose(1,0,2).reshape(20,4000)
        # Sorting the whole source once gives unique priorities. Restricting
        # these priorities to a new queue preserves the original tie order.
        priority = np.stack([np.lexsort((by_path(tie), -by_path(scores[m])), axis=-1).argsort(axis=-1)
                             for m in REPARTITION]).astype(np.int32)
        events = by_path(y)
        for draw in range(1,101):
            perm = (2*rng.permutation(2000)[:,None] + np.arange(2)).reshape(40,100)
            best = np.argpartition(priority[:,:,perm], 9, axis=-1)[..., :10]
            selected = np.take_along_axis(events[:,perm][None,...], best, axis=-1)
            matched = selected.sum(axis=(1,2,3))
            rows.append(dict(dataset=source, draw=draw, **dict(zip(REPARTITION, map(int, matched), strict=True))))
        for method in REPARTITION:
            series = np.array([r[method] for r in rows[-100:]])
            values = {"caught":series}
            if method!="U":
                values["U_minus_method"] = np.array([r["U"] for r in rows[-100:]])-series
            for key, v in values.items():
                paired = key=="U_minus_method"
                summaries.append(dict(dataset=source, metric=key, method=method, mean=v.mean(),
                    sd=v.std(ddof=1), minimum=int(v.min()), median=float(np.median(v)), maximum=int(v.max()),
                    u_higher=int((v>0).sum()) if paired else "", tied=int((v==0).sum()) if paired else "",
                    u_lower=int((v<0).sum()) if paired else ""))
    return dict(stress_original_blocks=original, stress_intervals=intervals, stress_queues=rows,
                stress_queue_summary=summaries)

KEYS = {
    "quota":"dataset method", "policy_details":"dataset method level key",
    "stress_queue_summary":"dataset metric method",
    "contrasts":"dataset panel metric comparator_slot method_id",
    "block_effects":"dataset panel metric comparator_slot method_id block_id",
    "panel_scores":"dataset panel method", "path_scores":"dataset path method",
    "reliability":"dataset panel method bin", "policy_sensitivity":"dataset method policy",
    "overlap":"dataset comparator policy", "transitions":"dataset stratum", "bit_errors":"dataset",
    "stress_original_blocks":"dataset block method", "stress_intervals":"dataset comparator endpoint",
    "stress_queues":"dataset draw",
}


ARCHIVE_ONLY = {"bit_errors": ("pre_final_access_records",)}


def _compare(rows, reference, name, *, check_schema=True):
    """Check regenerated fields against the archived values. Never use references to fit or rank."""
    fields = KEYS[name].split()
    def key(row):
        return tuple(str(row[k]) for k in fields)
    with reference.open(encoding="utf-8-sig", newline="") as f:
        baseline = list(csv.DictReader(f))
    old = {key(r):r for r in baseline}
    _check(len(old)==len(baseline)==len(rows) and old.keys()=={key(r) for r in rows}, name+" grid")
    if check_schema:
        # The recorded measurements omit the original access-log counts.
        excluded = set(ARCHIVE_ONLY.get(name, ()))
        expected = set(baseline[0])
        _check(excluded <= expected, name+" missing archived field")
        _check(all(set(row)==expected-excluded for row in rows), name+" recomputed field mismatch")
    maximum = 0.
    for row in rows:
        k = key(row)
        for col, value in row.items():
            target = old[k][col]
            label = (name,k,col,value,target)
            if isinstance(value, (float, np.floating)):
                delta = abs(float(target)-float(value))
                maximum = max(maximum, delta)
                _check(math.isclose(float(value), float(target), abs_tol=1e-10, rel_tol=1e-12), label)
            else:
                _check(str(value)==target, label)
    return maximum


def run(root: Path, scores: dict, ranks: dict, errors: np.ndarray,
        previous_errors: np.ndarray, out: Path, raw: dict | None = None) -> dict:
    """Recompute endpoints on the entire paired grid. Rank one is the highest score."""
    root, out = Path(root), Path(out)
    _check(out.resolve() != (root/"evidence").resolve(), "source and output directory must differ")
    out.mkdir(parents=True, exist_ok=True)
    for e in (errors, previous_errors):
        _check(e.shape==GRID and e.dtype.kind in "iu" and ((e>=0) & (e<=256)).all(), "error counts")
    with np.load(root/"data"/"order.npz", allow_pickle=False) as f:
        tie = f["tie"]
    with np.load(root/"data"/"outcomes.npz", allow_pickle=False) as f:
        start_errors = f["start_errors"]
    _check(tie.shape==GRID and (np.sort(tie.reshape(2,-1))==np.arange(80000)).all(), "tie priorities")
    for m in METHODS:
        p = scores[m]
        _check(p.shape==GRID and ((p>=0)&(p<=1)).all(), (m,"calibrated probabilities"))
        if raw is not None:
            a = raw[m]
            _check(a.shape==GRID and ((a>=0)&(a<=1)).all(), (m,"raw probabilities"))
        regenerated = np.lexsort((tie,-p),axis=-1).argsort(axis=-1)+1
        _check(np.array_equal(regenerated,ranks[m]), (m,"queue ranks"))
    y, prev = errors>0, previous_errors>0
    tables, decisions = _contrasts(scores, ranks, y)
    tables.update(_calibration(scores, ranks, raw, y))
    tables.update(_policies(scores, ranks, y, prev, errors, previous_errors, tie, start_errors, raw))
    tables.update(_repartition(scores, ranks, y, prev, tie))
    _check(tables.keys()==KEYS.keys(), "output coverage")
    differences = {}
    for name, records in tables.items():
        differences[name] = _compare(records, root/"evidence"/(name+".csv"), name,
                                     check_schema=raw is not None)
    for name, records in tables.items():
        with (out/(name+".csv")).open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=tuple(records[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    return dict(status="MATCH", requests=int(y.size), decisions=decisions,
                raw_diagnostics=raw is not None, archive_only_fields=ARCHIVE_ONLY,
                rows={k:len(v) for k,v in tables.items()},
                max_absolute_differences=differences)
