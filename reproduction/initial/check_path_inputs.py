"""Score S and U one path at a time with no outcomes, bit changes, or cross-path observations."""
from pathlib import Path
import argparse
import json
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "2"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np
import gru


def score(path, starts, distances, priority, weights, theta, engine):
    """Use only the current path. Repeated copies preserve the original CUDA batch geometry."""
    batch = starts.reshape(-1, 29)
    if engine == "cuda":
        g = gru.cuda_infer(weights, batch, [path] * 20, "GRU11")
        if not np.all(g == g[:, :1]):
            raise ValueError(f"Different recurrent outputs for replicas of {path}")
    else:
        g = gru.infer(weights, batch, [path], "GRU11")
    seed11 = g[:, 0].reshape(*starts.shape[:-1], 1)
    columns = [len(path), *[float(c == path[-1]) for c in "ABC"],
               *[float(c == op) for op in path.ljust(5) for c in "ABC"]]
    encoded = np.broadcast_to(columns, starts.shape[:-1] + (19,))
    quantiles = np.quantile(distances, [0, .1, .25, .5, .75, .9, 1.], axis=-1)
    margins = np.moveaxis(quantiles, 0, -1).astype("float32")
    result = {}
    for model in ("S", "U"):
        p = theta["params"][model]
        a, b = theta["calibration"][model]
        components = [encoded, starts, seed11]
        if model == "U":
            components.append(margins)
        x = np.concatenate(components, axis=-1)
        logit = np.sum((x - p["mu"]) / p["sd"] * p["beta"][1:], axis=-1) + p["beta"][0]
        raw = np.clip(1. / (1. + np.exp(-logit)), 1e-12, 1. - 1e-12)
        q = 1. / (1. + np.exp(-a - b * np.log(raw / (1. - raw))))
        result["score_" + model] = q
        result["rank_" + model] = np.lexsort((priority, -q), axis=-1).argsort(axis=-1) + 1
    return result


def run(data, results, engine):
    """Check against the fresh calculation with matching arithmetic after all scores are fixed."""
    paths = json.loads((data / "design.json").read_bytes())["paths"]
    if (results / "fresh").is_dir():
        results = results / "fresh"
    theta = json.loads((results / "parameters.json").read_bytes())
    with np.load(data / "test_inputs.npz", allow_pickle=False) as x:
        start, margins = x["state0"], x["margins"]
    with np.load(data / "models.npz", allow_pickle=False) as z:
        weights = {k:z[k] for k in z.files if k.startswith("GRU11_")}
    with np.load(data / "order.npz", allow_pickle=False) as z:
        priority = z["tie"]
    if start.shape != (2,40,100,29) or margins.shape != (2,40,20,100,256) or len(set(paths)) != 20:
        raise ValueError("Unexpected grid for the path check")
    estimates = [score(path, start, margins[:, :, j], priority[:, :, j], weights, theta, engine)
                 for j, path in enumerate(paths)]
    checks = {}
    with np.load(results / "predictions.npz", allow_pickle=False) as recorded:
        for m in ("S", "U"):
            q, r = [np.stack([values[k + m] for values in estimates], axis=2) for k in ("score_", "rank_")]
            delta = float(np.max(np.abs(q - recorded["score_" + m])))
            changes = int(np.count_nonzero(r != recorded["rank_" + m]))
            checks[m] = dict(rows=q.size, max_abs_score=delta, rank_differences=changes)
            if not delta < 1e-10 or changes:
                raise ValueError(f"{m} path check failed for {engine}: {checks[m]}")
    return dict(status="MATCH", engine=engine, checks=checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path, help="Output from reproduce.py or core.py")
    cli.add_argument("--engine", choices=("numpy", "cuda"), required=True)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    args = cli.parse_args()
    print(json.dumps(run(args.data, args.results, args.engine), indent=2, allow_nan=False))
