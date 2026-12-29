"""Replay the primary within-path rankings and post hoc margin diagnostics.

The inputs start at recorded decoder summaries and recurrent forecasts.
Rank checks precede outcome access. All contrasts here are descriptive.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

DATA = Path(__file__).resolve().parent / "data" / "primary.npz"
SOURCES = ("COCO", "OI")
PATHS = "BA CB AC ACB BAC CBA ABCA BCAB ABCAB BCABC AAB BAA BBC CBB CCA ACC ACBA BACB BACAB ACBBC".split()
SEEDS = (11, 23, 37, 53, 71)
GRID = (2, 40, 20, 100)  # source, block, path, request
QUOTA = 10
# Digests from data/rank_checks.json, serialized in the original anonymous order.
RANK_HASH = {
    "PRE_MIN": "18013cafb1258294ef4ca94247ce221c7b1ab6248c778ccad89a82aca98fcfd4",
    "U": "3ad3d8fe53155b27385f0fed643bd8669dfd4821bd8b0b71d0ad385eed486c70",
}


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def rank(key: np.ndarray, priority: np.ndarray) -> np.ndarray:
    """One-based within-queue ranks with the recorded tie order."""
    order = np.lexsort((priority, key), axis=-1)
    return (np.argsort(order, axis=-1) + 1).astype(np.uint8)


def scores(data) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Reconstruct raw and calibrated probabilities of both frozen models."""
    path19 = np.array([[len(p), *(p[-1] == a for a in "ABC"),
                        *(op == a for op in p.ljust(5) for a in "ABC")]
                       for p in PATHS], dtype=np.float64)
    start, gru, margins = data["start"], data["gru"], data["margins"]
    require(start.shape == (2, 40, 100, 29) and np.isfinite(start).all(), "Starting states")
    require(gru.shape == GRID + (5,) and np.all((gru >= 0) & (gru <= 1)), "GRU scores")
    require(margins.shape == GRID + (7,) and np.isfinite(margins).all()
            and np.all(margins[..., 0] >= 0) and np.all(np.diff(margins) >= 0), "Margins")
    # The predictor used float32 state summaries. The direct rule below uses
    # the original float64 distances so even a rounding-induced tie is tested.
    state = margins.astype(np.float32)
    result = {}
    for model, width in (("PRE_MIN", 20), ("U", 56)):
        mu, sd, beta, cal = (data[f"{model}_{key}"] for key in ("mu", "sd", "beta", "cal"))
        require(mu.shape == sd.shape == (width,) and np.all(sd > 0)
                and beta.shape == (width + 1,) and cal.shape == (2,) and cal[1] >= 1e-6
                and np.isfinite(np.concatenate((mu, sd, beta, cal))).all(), f"{model} parameters")
        if model == "PRE_MIN":
            require(beta[-1] < 0, "Expected a negative minimum-margin coefficient")
        raw = np.empty(GRID)
        for i in range(len(SOURCES)):
            x = np.empty(GRID[1:] + (width,))
            x[..., :19] = path19[:, None, :]
            if model == "PRE_MIN":
                x[..., 19] = state[i, ..., 0]
            else:
                x[..., 19:48] = start[i, :, None, :, :]
                x[..., 48] = gru[i, ..., 0]  # seed 11
                x[..., 49:] = state[i]
            x -= mu
            x /= sd
            raw[i] = expit(x @ beta[1:] + beta[0])
        q = expit(cal[0] + cal[1] * logit(np.clip(raw, 1e-12, 1 - 1e-12)))
        require(np.isfinite(q).all(), f"{model} probabilities")
        result[model] = (raw, q)
    return result


def quartiles(margin: np.ndarray, correct: np.ndarray, failed: np.ndarray) -> dict:
    """Condition on a correct pre-final decode and include ties in each tail."""
    rows = {}
    for j, path in enumerate(PATHS):
        mask = correct[:, j, :]
        values = margin[:, j, :][mask]
        events = failed[:, j, :][mask]
        q25, q75 = np.quantile(values, (0.25, 0.75), method="linear")
        low, high = events[values <= q25], events[values >= q75]
        rows[path] = {"bottom": [int(low.sum()), int(low.size)],
                      "top": [int(high.sum()), int(high.size)]}
    j, k = PATHS.index("ACB"), PATHS.index("ACC")
    require(np.array_equal(correct[:, j], correct[:, k])
            and np.array_equal(margin[:, j], margin[:, k]), "ACB/ACC prefix mismatch")
    return rows


def verify() -> dict:
    """Check full rankings, selected sets, case counts and the paired AC prefix."""
    with np.load(DATA, allow_pickle=False) as data:
        priority = data["priority"]
        require(priority.shape == GRID and np.all(np.sort(priority) == np.arange(100)),
                "Each queue must contain 100 different tie priorities")
        minimum = data["margins"][..., 0]
        predictions = scores(data)
        direct = rank(minimum, priority)
        ranks = {model: rank(-q, priority) for model, (_, q) in predictions.items()}
        for model, r in ranks.items():
            require(sha256(r.astype("<u2").tobytes()).hexdigest() == RANK_HASH[model],
                    f"{model} rank digest mismatch")
            require(np.array_equal(r, data["rank_" + model]), f"{model} rank mismatch")
        require(np.array_equal(direct, ranks["PRE_MIN"]), "Direct minimum ordering changed")
        picks = {name: r <= QUOTA for name, r in dict(ranks, direct=direct).items()}
        require(all(np.all(mask.sum(-1) == QUOTA) for mask in picks.values()), "Incorrect quota")
        require(np.array_equal(picks["direct"], picks["PRE_MIN"]), "Top-ten sets differ")

        correct, failed = data["pre_correct"], data["failed"]
        require(correct.shape == failed.shape == GRID and correct.dtype == failed.dtype == bool,
                "Outcome format")
        seed_scores = data["gru"].astype(np.float64)
        results = {
            "scope": "Post hoc, ten checks per 100 requests within each path",
            "rank_sha256": RANK_HASH,
            "minimum_coefficient": float(data["PRE_MIN_beta"][-1]),
            "minimum_calibration": data["PRE_MIN_cal"].tolist(),
            "tail_format": "[final failures, pre-final successes in this tail]",
            "sources": {},
        }
        for i, source in enumerate(SOURCES):
            hits = {name: int((sel[i] & failed[i]).sum()) for name, sel in picks.items()}
            rows = quartiles(minimum[i], correct[i], failed[i])
            higher = sum(a * d > b * c for row in rows.values()
                         for (a, b), (c, d) in [(row["bottom"], row["top"])])
            require((hits["PRE_MIN"], hits["U"], higher) ==
                    ((5628, 5994, 20), (5877, 6289, 19))[i], f"{source} study counts")
            require(rows["AC"]["bottom"] == ([410, 1000], [402, 1000])[i]
                    and rows["AC"]["top"] == ([388, 1000], [429, 1000])[i]
                    and rows["ACB"]["bottom"] == ([303, 612], [306, 600])[i]
                    and rows["ACC"]["bottom"] == ([44, 612], [48, 600])[i],
                    f"{source} quartile counts")
            # The first ten paths are the established panel. This summarizes
            # raw GRU forecasts and does not repeat the training of U.
            loss = np.mean((seed_scores[i, :, :10] - failed[i, :, :10, :, None]) ** 2,
                           axis=(0, 1, 2))
            results["sources"][source] = {
                "requests": int(direct[i].size), "queues": int(direct[i].size // GRID[-1]),
                "checks_per_policy": int(picks["direct"][i].sum()),
                "equal_ranks": int((direct[i] == ranks["PRE_MIN"][i]).sum()),
                "equal_top_ten_sets": int((picks["direct"][i] == picks["PRE_MIN"][i]).all(-1).sum()),
                "detections": hits, "U_minus_direct": hits["U"] - hits["direct"],
                "pre_correct": int(correct[i].sum()), "new_failures": int((correct[i] & failed[i]).sum()),
                "bottom_rate_above_top_paths": int(higher), "quartiles": rows,
                "established_raw_gru_brier": dict(zip(map(str, SEEDS), loss.tolist())),
            }
    return results


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
