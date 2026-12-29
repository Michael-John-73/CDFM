"""Recover cutoff decisions, group coverage and paired effects from anonymous inputs."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EXPECTED = ROOT / "expected"
SOURCES = {"COCO": 160, "OI": 40}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def reference_rows(name, source):
    with (EXPECTED / name).open(encoding="utf-8-sig", newline="") as stream:
        return [r for r in csv.DictReader(stream) if r["source"] == source]


def score(features, model, key):
    """Apply one frozen logistic head and its independent calibration map."""
    mu, sd, beta, cal = [model[key + "_" + field] for field in ("mu", "sd", "beta", "cal")]
    check(mu.size == sd.size == features.shape[-1] == beta.size - 1, key + " dimension")
    check(np.all(sd > 0) and cal.shape == (2,) and cal[1] > 0, key + " scales")
    z = (features - mu.reshape(-1)) / sd.reshape(-1)
    beta = beta.reshape(-1)
    risk = expit(beta[0] + z @ beta[1:])
    return expit(cal[0] + cal[1] * logit(risk.clip(1e-12, 1-1e-12)))


def check_boundary_only(d, tie, start_features, margins, model, reference):
    """Recompute U only for contested cutoff ties, without using stored U scores."""
    threshold = np.sort(d, axis=-1)[..., -10, None]
    selected = d > threshold
    equal = d == threshold
    seats = 10 - selected.sum(-1)
    contested = equal.sum(-1) > seats
    selected |= equal & ~contested[..., None]
    needed = equal & contested[..., None]
    candidates = np.concatenate((start_features[needed], margins[needed]), axis=-1)
    scores = score(candidates, model, "U")
    check(np.isfinite(scores).all(), "Nonfinite boundary score")
    # Boolean indexing and argwhere both traverse queues in row-major order.
    offset = 0
    for block, path in np.argwhere(contested):
        idx = np.flatnonzero(needed[block, path])
        end = offset + len(idx)
        order = np.lexsort((tie[block, path, idx], -scores[offset:end]))
        selected[block, path, idx[order[:seats[block, path]]]] = True
        offset = end
    check(offset == scores.size, "Boundary score count")
    check(np.array_equal(selected, reference), "Boundary-only selection differs from full ranking")
    return {"scores_computed": offset, "matched_queues": int(threshold.size),
            "selected": int(selected.sum())}


def reconstruct(source, paths, model):
    """Generate selections before reading outcomes. The group index is implicit."""
    b = SOURCES[source]
    shape = (b, 20, 100)
    with np.load(DATA / (source + ".npz"), allow_pickle=False) as data:
        start, recurrent, margins = data["state0"], data["b3"], data["margin7"]
        tie, d = data["tie"], data["changes"].astype(np.int32)
        u, p = data["u"], data["p"]
    check(start.shape == (b, 100, 29) and margins.shape == shape + (7,), source + " features")
    check(all(v.shape == shape for v in [recurrent, tie, d, u, p]), source + " grid")
    check(np.all((d >= 0) & (d <= 256)), source + " bit count")
    check(np.all(np.diff(margins, axis=-1) >= 0) and margins.min() >= 0, source + " quantiles")
    for v in [recurrent, u, p]:
        check(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1, source + " scores")
    # Tie ranks are global within each path, so the same input supports new queues.
    priority = tie.transpose(1, 0, 2).reshape(20, -1)
    check(np.all(np.sort(priority, axis=1) == np.arange(100*b)), source + " tie permutation")
    x = np.empty(shape + (49,), dtype=np.float64)
    x[..., 0] = np.array([len(path) for path in paths])[:, None]
    for column, op in enumerate("ABC"):
        x[..., 1+column] = np.array([path[-1] == op for path in paths])[:, None]
        for step in range(5):
            x[..., 4+3*step+column] = np.array([path[step:step+1] == op for path in paths])[:, None]
    x[..., 19:48] = start[:, None, :, :]
    x[..., 48] = recurrent
    s = score(x, model, "S")
    u_check = score(np.concatenate((x, margins), axis=-1), model, "U")
    np.testing.assert_allclose(u_check, u, rtol=0, atol=1e-10)
    check(np.isfinite(s).all(), source + " S scores")
    keys = {"D": (-d,), "U": (-u,), "P": (-p,), "DU": (-u, -d),
            "DP": (-p, -d), "DS": (-s, -d)}
    ranks, hashes = {}, {}
    local_order = tie.argsort(axis=-1)
    for method, key in keys.items():
        rank = np.lexsort((tie, *key), axis=-1).argsort(axis=-1) + 1
        ranks[method] = rank
        # The original arrays store each queue in its own deterministic tie order.
        ordered = np.take_along_axis(rank, local_order, axis=-1)
        hashes[method] = sha256(ordered.astype("<u2").tobytes()).hexdigest()
    boundary = check_boundary_only(d, tie, x, margins, model, ranks["DU"] <= 10)
    return ranks, hashes, d, u, local_order, float(np.max(abs(u - u_check))), boundary


def collapse(mask):
    """Map B x paths x requests to B x groups, with two adjacent payloads per group."""
    return mask.any(axis=1).reshape(len(mask), 50, 2).any(axis=-1)


def paired(values):
    """Individual two-sided 95% t interval over independent source blocks."""
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    half = float(t.ppf(.975, len(values) - 1) * sd / np.sqrt(len(values)))
    return {"mean": mean, "sd": sd, "lower": mean-half, "upper": mean+half}


def verify_blocks(source, masks, events):
    """Compare whole block vectors as multisets because the anonymous CSV is reordered."""
    cols = {}
    for name in ("all", "D", "U", "DU", "DS"):
        sel = masks.get(name, True)
        for label, event in events.items():
            hit = event & sel
            cols[f"{name}_{label}"] = hit.sum((1, 2))
            cols[f"{name}_groups_{label}"] = collapse(hit).sum(1)
        if name != "all":
            cols[name + "_references"] = sel.any(1).sum(1)
    for left, right in [("D", "DU"), ("DU", "D")]:
        difference = masks[left] & ~masks[right]
        cols[left + "_only_persistent"] = (difference & events["persistent"]).sum((1, 2))
        only = collapse(masks[left] & events["total"]) & ~collapse(masks[right] & events["total"])
        cols[left + "_only_groups"] = only.sum(1)

    rows = reference_rows("posthoc_blocks.csv", source)
    check(len(rows) == SOURCES[source] and set(rows[0]) == set(cols) | {"block", "source"},
          source + " anonymous block schema")
    expected = Counter(tuple(int(r[k]) for k in cols) for r in rows)
    actual = Counter(zip(*cols.values()))
    check(expected == actual, source + " discrepancy in paired block counts")

    total = {name: int(values.sum()) for name, values in cols.items()}
    estimates = {}
    for key, scale in (("total", .5), ("new", .5), ("persistent", .5), ("groups_total", 2.0)):
        for alt in ("D", "DS", "U"):
            delta = cols["DU_" + key] - cols[alt + "_" + key]
            estimates["DU_minus_" + alt + "_" + key] = {
                "difference": int(delta.sum()), **paired(delta * scale)}
    return total, estimates


def compare_prespecified(source, masks, events):
    """Check the original fixed-quota estimates and t intervals, including the DP control."""
    reference = reference_rows("contrasts.csv", source)
    check(len(reference) == 5, source + " original contrasts")
    for row in reference:
        event = events[row["measure"]]
        alt = masks[row["comparator"]]
        diff = (masks["DU"] & event).sum((1, 2)) - (alt & event).sum((1, 2))
        for field, value in paired(diff * .5).items():
            check(abs(value - float(row[field])) < 1e-10, source + " " + row["endpoint"] + " " + field)


def diagnostics(source, paths, panels, d, u, order, masks, y, pre, err):
    """Eligibility, path-specific gains, coverage of tied sets and forecast bias."""
    boundary = np.partition(d, 90, axis=-1)[..., 90, None]
    tied = d == boundary
    above = d > boundary
    n, free = tied.sum(-1), 10 - above.sum(-1)
    disputed = n > free
    scored = np.where(disputed, n, 0)
    change = masks["DU"] ^ masks["D"]
    check(not np.any(change & ~(tied & disputed[..., None])), source + " changes outside cutoff")
    probability = (tied & y).sum(-1) / n
    expected = (above & y).sum() + np.sum(free * probability)
    variance = free * probability * (1-probability) * (n-free) / np.maximum(n-1, 1)
    hit = {key: value & y for key, value in masks.items()}
    gain = {key: (hit["DU"].sum((0, 2)) - hit[key].sum((0, 2))).tolist()
            for key in ("D", "U", "DP")}
    bias = {}
    for label, panel in panels.items():
        indices = [paths.index(name) for name in panel]
        bias[label] = float(100*(u[:, indices].mean() - y[:, indices].mean()))
    cases = {}
    if source == "COCO":
        for path in ("BAC", "BBC"):
            pos = (0, paths.index(path))
            ix = order[pos]
            cases[path] = {m: {"checks": (np.flatnonzero(masks[m][pos][ix])+1).tolist(),
                                "caught": int(hit[m][pos].sum())} for m in ("D", "DU")}
            if path == "BAC":
                cases[path]["examples"] = {
                    str(v): [float(u[pos][ix[v-1]]), int(pre[pos][ix[v-1]]), int(err[pos][ix[v-1]])]
                    for v in (8, 35)}
    return {
        "contested": int(disputed.sum()), "tied_100": int((n == 100).sum()),
        "zero_ties": int(((boundary[..., 0] == 0) & disputed).sum()),
        "scores_needed": int(scored.sum()), "score_fraction": float(scored.sum()/d.size),
        "uniform_D_expected": float(expected), "uniform_D_sd": float(np.sqrt(variance.sum())),
        "DU_minus_by_path": {m: dict(zip(paths, values)) for m, values in gain.items()},
        "path_wins_ties_losses": {m: [int(np.sum(np.sign(values) == sign))
                                      for sign in (1, 0, -1)] for m, values in gain.items()},
        "bias_pp": bias, "first_block_examples": cases}


def verify():
    """Return independent-test results after checking the frozen and post hoc benchmarks."""
    design = json.loads((DATA/"design.json").read_text(encoding="utf-8"))
    # The post hoc comparisons use the original queues and do not enter the H12 or H13 tests.
    ds_reference = json.loads((EXPECTED / "ds_rank_sha256.json").read_text(encoding="utf-8"))
    paths = design["paths"]
    check(len(set(paths)) == 20 and design["quota"] == 10, "study design")
    with np.load(DATA/"heads.npz", allow_pickle=False) as archive:
        params = dict(archive)
    results = {}
    for source, blocks in SOURCES.items():
        ranks, hashes, d, u, order, error, boundary = reconstruct(source, paths, params)
        locked = design["fixed_rank_sha256"][source]
        check(set(locked) == {"D", "U", "P", "DU", "DP"}, source + " policy names")
        check(all(hashes[name] == value for name, value in locked.items()), source + " fixed ranks")
        check(hashes["DS"] == ds_reference[source], source + " post hoc D-to-S ranking")
        masks = {method: rank <= 10 for method, rank in ranks.items()}
        with np.load(DATA/(source + ".npz"), allow_pickle=False) as archive:
            initial, pre, final = (archive[key] for key in ("start_errors", "pre_errors", "final_errors"))
        for arr in [initial, pre, final]:
            check(arr.shape == d.shape and arr.min() >= 0 and arr.max() <= 256, source + " errors")
        check(np.all(initial == initial[:, :1]), source + " initial errors")
        y, previous = final > 0, pre > 0
        events = {"total": y, "new": y & ~previous, "persistent": y & previous}
        totals, estimates = verify_blocks(source, masks, events)
        compare_prespecified(source, masks, events)
        extra = diagnostics(source, paths, design["panels"], d, u, order, masks, y, pre, final)
        check(boundary["scores_computed"] == extra["scores_needed"], source + " candidate count")
        results[source] = {
            "verified_blocks": blocks, "requests": d.size, "rank_digests": hashes,
            "verified_original_rank_sets": len(locked), "verified_original_t_intervals": 5,
            "verified_posthoc_DS_ranks": d.size,
            "max_U_error": error, "counts": totals, "posthoc": estimates,
            "initial_errors_in_starts": int((initial[:, 0] > 0).sum()),
            "mean_distinct_references": {m: totals[m+"_references"]/blocks
                                         for m in ("D", "U", "DS", "DU")},
            "boundary_only": boundary, "diagnostics": extra}
    return results


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
