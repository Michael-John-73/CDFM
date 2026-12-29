"""Reproduce the earlier state-replacement study from paired raw predictions and final events."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

PATHS = ("BA", "CB", "AC", "ACB", "BAC", "CBA", "ABCA", "BCAB", "ABCAB", "BCABC")
SEEDS = (11, 23, 37, 53, 71)
ARMS = ("F", "C", "V")  # free rollout, repeated simulated state, observed state


def compute(probability: np.ndarray, outcome: np.ndarray) -> dict:
    """Estimate paired losses, then average within each independent image group.

    Probability axes are group, fit seed, arm, payload, path. Label axes
    are group, payload, path. The two panels share the same image groups.
    """
    n = 4640
    if probability.shape != (n,5,3,2,10) or outcome.shape != (n,2,10):
        raise ValueError("Incomplete observation-time grid")
    if not np.isin(outcome,(0,1)).all() or not ((probability>=0) & (probability<=1)).all():
        raise ValueError("Invalid prediction or final event")
    loss = (probability-outcome[:,None,None,:,:])**2
    ell = math.log(4/0.0125)
    rows = {}
    for panel, idx in [("O", slice(0,6)), ("L", slice(6,10))]:
        results = {}
        passed = True
        for comparator in ("F","C"):
            delta = loss[:,:,ARMS.index(comparator),:,idx] - loss[:,:,ARMS.index("V"),:,idx]
            groups = delta.mean(axis=(1,2,3))
            mean, variance = float(groups.mean()), float(groups.var(ddof=1))
            radius = math.sqrt(2*variance*ell/n) + 14*ell/(3*(n-1))
            verdict = ("DESCRIPTIVE_ONLY" if not passed else
                       "SUPPORTED" if mean-radius>0 else "NOT_SUPPORTED")
            passed = passed and mean-radius>0
            results[comparator+"V"] = dict(n=n, mean=mean, variance=variance, lower=mean-radius,
                                           upper=mean+radius, verdict=verdict)
        rows[panel] = results
    return rows


def compare(root: Path, results: dict) -> float:
    """Compare all four source-group estimates with the published interval summaries."""
    with (root/"evidence"/"state_replacement.csv").open(encoding="utf-8-sig", newline="") as f:
        reference = list(csv.DictReader(f))
    if len(reference)!=4 or len({(r["panel"],r["contrast"]) for r in reference})!=4:
        raise ValueError("Expected one row per panel and comparison")
    largest = 0.
    for row in reference:
        result = results[row["panel"]][row["contrast"]]
        for key in ("n","variance","mean","lower","upper"):
            difference = abs(result[key]-float(row[key]))
            if not difference<=1e-12:
                raise ValueError(f"Observation-time mismatch for {row['panel']} {row['contrast']} {key}")
            largest = max(largest,difference)
    return largest


def run(root: Path) -> dict:
    """Verify prediction-level calculations without any source image or request identifier."""
    root = Path(root)
    with np.load(root/"data"/"earlier.npz", allow_pickle=False) as z:
        probability, outcome = z["probability"], z["outcome"]
    results = compute(probability,outcome)
    difference = compare(root, results)
    return dict(status="MATCH", groups=len(outcome), events=outcome.size, predictions=probability.size,
                max_absolute_difference=difference, results=results)


if __name__=="__main__":
    import json
    print(json.dumps(run(Path(__file__).resolve().parent),indent=2,allow_nan=False))
