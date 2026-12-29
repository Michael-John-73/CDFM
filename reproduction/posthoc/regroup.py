"""Recompute fixed-quota detections under post hoc changes to queue composition."""

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
BLOCKS = {"COCO": 160, "OI": 40}
SEED = 20261218
DRAWS = 100
METHODS = ("D", "U", "DU")
EVENTS = ("total", "persistent", "new")
FIELDS = ("source", "draw") + tuple(
    f"{event}_{name}" for event in EVENTS for name in (*METHODS, "DU_minus_D", "DU_minus_U")
)


def _load(source: str) -> dict[str, np.ndarray]:
    """Flatten original queues within each path, keeping paired messages adjacent."""
    blocks = BLOCKS[source]
    data = {}
    with np.load(ROOT / "data" / f"{source}.npz", allow_pickle=False) as archive:
        for name in ("changes", "u", "tie", "final_errors", "pre_errors"):
            values = archive[name]
            if values.shape != (blocks, 20, 100):
                raise ValueError(f"{source} {name}: unexpected shape {values.shape}")
            data[name] = values.transpose(1, 0, 2).reshape(20, blocks * 100)
    for name in ("changes", "final_errors", "pre_errors"):
        values = data[name]
        if values.dtype.kind not in "iu" or np.any((values < 0) | (values > 256)):
            raise ValueError(f"{source} {name}: expected bit counts from 0 to 256")
    scores = data["u"]
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"{source} u: expected finite probabilities")
    tie = data["tie"]
    if tie.dtype.kind not in "iu" or not np.all(np.sort(tie, axis=1) == np.arange(blocks * 100)):
        raise ValueError(f"{source}: tie must be a source-wide permutation on each path")
    # Cast to a signed type before negation so the descending sort handles zero and positive counts.
    data["changes"] = data["changes"].astype(np.int16)
    return data


def _tally(data: dict[str, np.ndarray], groups: np.ndarray) -> dict[str, int]:
    """Sort each new queue directly by the original policy keys before using outcomes."""
    # One ordering of source groups determines all 20 paths. Preserve both payloads.
    slots = (2 * groups[:, None] + np.arange(2)).reshape(-1, 100)
    tie = data["tie"][:, slots]
    d = -data["changes"][:, slots]
    u = -data["u"][:, slots]
    selected = {
        "D": np.lexsort((tie, d), axis=-1)[..., :10],
        "U": np.lexsort((tie, u), axis=-1)[..., :10],
        "DU": np.lexsort((tie, u, d), axis=-1)[..., :10],
    }
    final = data["final_errors"][:, slots] > 0
    previous = data["pre_errors"][:, slots] > 0
    result = {}
    for method, indices in selected.items():
        hit = np.take_along_axis(final, indices, axis=-1)
        failed_before = np.take_along_axis(previous, indices, axis=-1)
        result[f"total_{method}"] = int(hit.sum())
        result[f"persistent_{method}"] = int((hit & failed_before).sum())
        result[f"new_{method}"] = int((hit & ~failed_before).sum())
    for event in EVENTS:
        for base in ("D", "U"):
            result[f"{event}_DU_minus_{base}"] = result[f"{event}_DU"] - result[f"{event}_{base}"]
    return result


def verify() -> dict:
    """Check all 202 count records. Draw zero reproduces the original allocation."""
    with (ROOT / "expected" / "regroup_counts.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected regroup_counts.csv header")
        expected = list(reader)
    if len(expected) != len(BLOCKS) * (DRAWS + 1):
        raise ValueError(f"Expected 202 rows, found {len(expected)}")

    # Continue the same generator across sources, drawing COCO permutations first.
    rng = np.random.Generator(np.random.PCG64(SEED))
    summary = {}
    checked = 0
    for source, blocks in BLOCKS.items():
        data = _load(source)
        records = []
        for draw in range(DRAWS + 1):
            groups = np.arange(blocks * 50) if draw == 0 else rng.permutation(blocks * 50)
            counts = _tally(data, groups)
            row = {"source": source, "draw": draw, **counts}
            reference = expected[checked]
            if None in reference:
                raise ValueError(f"Extra field in row {checked + 2} of regroup_counts.csv")
            for name in FIELDS:
                if str(row[name]) != reference[name]:
                    raise ValueError(
                        f"{source} draw {draw}, {name}: computed {row[name]}, expected {reference[name]}"
                    )
            checked += 1
            records.append(counts)
        summary[source] = {}
        for name in ("total_DU_minus_D", "total_DU_minus_U", "new_DU_minus_D", "persistent_DU_minus_D"):
            differences = [row[name] for row in records[1:]]
            summary[source][name] = {
                "original": records[0][name],
                "minimum": min(differences),
                "maximum": max(differences),
                "positive": sum(x > 0 for x in differences),
                "zero": differences.count(0),
                "negative": sum(x < 0 for x in differences),
            }
    return {"verified_rows": checked, "fields_per_row": len(FIELDS), "draws_per_source": DRAWS,
            "seed": SEED, "generator": "PCG64", "sources": summary}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
